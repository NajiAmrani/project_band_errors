
"""
Two-stage (Coarse-to-Fine) geometry relaxation for tetragonal perovskites.

### Theoretical Basis (from Sheet 3, Sheet 4 & Project Notes):
1. **Error Cancellation (Sheet 3, Part 2):** Discretisation error at low `Ecut` is dominated by
   the core regions near the nuclei, which remain almost unchanged under small structural
   deformations. Thus, the error shifts (E_coarse(p) ≈ E_exact(p) + C),
   meaning equilibrium parameters converge much faster than total energies (because the gradient
   of the energy does not see a constant shift in the energy).
2. **Brillouin-Zone Sampling (Sheet 4, Part 2):** For insulators, the k-point integrand is
   smooth and periodic, so errors decay exponentially with grid density, and runtime scales
   roughly linearly with the number of irreducible k-points.
3. **Basis Regularization (Project Notes & Sheet 3 Ex. 2c):** At low `Ecut`, changing cell
   parameters causes discrete jumps in the number of plane waves inside |k + G|²/2 ≤ Ecut.
   `BlowupCHV()` (default in `relax_batio3_full`) smooths the kinetic energy near `Ecut`,
   regularizing the PES across discontinuities at the cost of a small systematic bias at low
   `Ecut`, which is removed in Stage 2.
4. **Switching Tolerance (`optim_tol_coarse`):** Converging Stage 1 beyond the coarse-grid
   bias wastes steps on a slightly shifted minimum, whereas stopping too early leaves too
   many expensive iterations for Stage 2.
"""
### Razionalizzazione delle scelte numeriche nella strategia *Coarse-to-Fine*

Le scelte dei parametri nella nostra ottimizzazione multi-stadio non sono arbitrarie, ma discendono direttamente dalle analisi dei task precedenti:

* **Scelta di `Ecut_coarse` e ruolo di `BlowupCHV()`:** Dallo studio di convergenza (Task 1.2)
 e dallo Sheet 3 emerge che, grazie alla *cancellazione degli errori*, le derivate dell'energia 
 (forze e stress) e quindi la posizione del minimo convergono molto più rapidamente dell'energia 
 totale rispetto al cutoff. Usare un cutoff ridotto come `Ecut_coarse = 30` permette di percorrere 
 quasi tutto il tragitto verso il minimo a una frazione del costo per iterazione. 
 L'impiego di `kinetic_blowup = BlowupCHV()` è qui essenziale per smussare le discontinuità generate dai gradini nel numero di onde piane al variare del volume della cella.

 * **Scelta di `kgrid_coarse`:** Poiché lo stimatore perturbativo `refine_scfres` (Task 3.1)
  cattura solo l'errore dovuto al troncamento di `Ecut` a griglia di punti *k* fissata, non fornisce
   un bound diretto sull'errore in `kgrid`. Si adotta quindi una griglia intermedia `kgrid_coarse = (4, 4, 4)`
    (la stessa usata come riferimento *rough* nella Task 3.1), sufficiente a fornire forze e stress stabili nello Stadio 1.

* **Scelta di `optim_tol_coarse` (bilanciamento sull'errore $\delta\mathbf{G}$):** Nella Task 3.1 abbiamo stimato 
l'errore di discretizzazione sul gradiente $\delta\mathbf{G}$ al cutoff ridotto (`Ecut = 30`).
 Questo valore fissa il "rumore di fondo" della base *coarse*: convergere lo Stadio 1 a una tolleranza 
 `optim_tol_coarse` molto inferiore a $\lVert \delta\mathbf{G}_{\text{scaled}} \rVert_\infty$ sarebbe computazionalmente inutile,
  poiché rifinirebbe un minimo intrinsecamente affetto dal bias della discretizzazione.
   Fissiamo quindi `optim_tol_coarse ≈ ||δG_scaled||_∞` (nel nostro caso dell'ordine di `1e-3`).

* **Scelta di `optim_tol_fine` e delle tolleranze SCF adattive:** Nello Stadio 2 si passa ai parametri convergenti della Task 1.1 con una tolleranza
 più stretta (`optim_tol_fine = 1e-4`), così da rimuovere il bias residuo dovuto a `Ecut_coarse`,
  `kgrid_coarse` e `BlowupCHV()` fino alla precisione richiesta su `p`.
   La tolleranza SCF è adattata dinamicamente al gradiente geometrico (`tol ∝ gnorm[]`):
    rimane rilassata lontano dal minimo (es. `scf_tol_max = 1e-4` nel *coarse* e `1e-5` nel *fine*) 
    per risparmiare iterazioni SCF superflue, e scende automaticamente ben al di sotto della 
    tolleranza geometrica vicino al minimo (`scf_tol_min = 1e-6` nel *coarse* e `1e-8` nel *fine*)
     per evitare che il rumore numerico sporchi forze e stress.


* **Costo del precondizionamento:** Il calcolo esplicito dell'Hessiana tramite differenze finite 
aggiunge un overhead iniziale di diverse valutazioni DFT che non è conveniente ripagare all'interno
 del solo Stadio 1 (*coarse*), già molto rapido. Il precondizionamento è invece vantaggioso solo
  nello Stadio 2 (*fine*), o ancor più quando si può riutilizzare a costo zero una matrice Jacobiana
   già calcolata nella Task 3.2[cite: 1, 2, 8].


function relax_strategy1(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=30, kgrid_coarse=(2, 2, 2),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false, perovskite=:BaTiO3)

    t0 = time()
    res_coarse = relax_perovskite_full(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose, perovskite=perovskite)
    t_coarse = time() - t0

    t1 = time()
    res_fine = relax_perovskite_full(res_coarse.p;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose, perovskite=perovskite)
    t_fine = time() - t1

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end

function relax_strategy1_adaptive(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=30, kgrid_coarse=(2, 2, 2),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false, perovskite=:BaTiO3)

    p_coarse, optim_coarse, t_coarse = relax_adaptive_scf(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        scf_tol_max=1e-4, scf_tol_min=1e-6,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose, perovskite=perovskite)

    p_fine, optim_fine, t_fine = relax_adaptive_scf(p_coarse;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        scf_tol_max=1e-5, scf_tol_min=1e-8,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose, perovskite=perovskite)

    res_coarse = (; p = p_coarse, optim_result = optim_coarse)
    res_fine   = (; p = p_fine,   optim_result = optim_fine)

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end

function relax_strategy1_adaptive_preconditioned(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=30, kgrid_coarse=(2, 2, 2),
        Ecut_hess=15, kgrid_hess=(2, 2, 2),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false,
        perovskite=:BaTiO3)

    p_coarse, optim_coarse, t_coarse = relax_adaptive_scf(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        scf_tol_max=1e-4, scf_tol_min=1e-6,
        P=nothing,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose,
        perovskite=perovskite)

    t0 = time()
    P_mat = compute_Hessian_preconditioner(p_coarse;
        Ecut_hess=Ecut_hess, kgrid_hess=kgrid_hess,
        functionals=functionals, pseudopotentials=pseudopotentials,
        perovskite=perovskite)
    t_hess = time() - t0

    p_fine, optim_fine, t_f = relax_adaptive_scf(p_coarse;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        scf_tol_max=1e-5, scf_tol_min=1e-8,
        P=P_mat,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose,
        perovskite=perovskite)
    t_fine = t_hess + t_f

    res_coarse = (; p = p_coarse, optim_result = optim_coarse)
    res_fine   = (; p = p_fine,   optim_result = optim_fine)

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end