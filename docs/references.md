# References

Every entry was checked against PubMed, bioRxiv, arXiv or the publisher's page before it was listed here.

## Method

1. **SFSC.** Singla J, White KL, Stevens RC, Alber F. Assessment of scoring functions to rank the quality of 3D subtomogram
   clusters from cryo-electron tomography. *J Struct Biol* 213(2):107727 (2021).
   [doi:10.1016/j.jsb.2021.107727](https://doi.org/10.1016/j.jsb.2021.107727)
2. **Adam.** Kingma DP, Ba J. Adam: A method for stochastic optimization. ICLR 2015.
   [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
3. **Adam on manifolds.** Bécigneul G, Ganea O-E. Riemannian adaptive optimization methods. ICLR 2019.
   [arXiv:1810.00760](https://arxiv.org/abs/1810.00760)

## Resolution and validation

4. **0.143 threshold.** Rosenthal PB, Henderson R. Optimal determination of particle orientation, absolute hand, and contrast
   loss in single-particle electron cryomicroscopy. *J Mol Biol* 333(4):721-745 (2003).
   [doi:10.1016/j.jmb.2003.07.013](https://doi.org/10.1016/j.jmb.2003.07.013)
5. **Gold-standard (independent half-set) refinement.** Scheres SHW, Chen S. Prevention of overfitting in cryo-EM structure
   determination. *Nat Methods* 9(9):853-854 (2012). [doi:10.1038/nmeth.2115](https://doi.org/10.1038/nmeth.2115)
6. **Phase-randomised (corrected) FSC.** Chen S, McMullan G, Faruqi AR, Murshudov GN, Short JM, Scheres SHW, Henderson R.
   High-resolution noise substitution to measure overfitting and validate resolution in 3D structure determination by single
   particle electron cryomicroscopy. *Ultramicroscopy* 135:24-35 (2013).
   [doi:10.1016/j.ultramic.2013.06.004](https://doi.org/10.1016/j.ultramic.2013.06.004)

## Software used as baselines and for preprocessing

7. **RELION 5 (tomography).** Burt A, Toader B, Warshamanage R, von Kügelgen A, Pyle E, Zivanov J, Kimanius D, Bharat TAM,
   Scheres SHW. An image processing pipeline for electron cryo-tomography in RELION-5. *FEBS Open Bio* 14(11):1788-1804 (2024).
   [doi:10.1002/2211-5463.13873](https://doi.org/10.1002/2211-5463.13873)
   The RELION baseline on the simulated sets uses RELION's subtomogram route with a 3D CTF volume per particle (here the
   wedge): Bharat TAM, Russo CJ, Löwe J, Passmore LA, Scheres SHW. Advances in single-particle electron cryomicroscopy structure
   determination applied to sub-tomogram averaging. *Structure* 23(9):1743-1753 (2015).
   [doi:10.1016/j.str.2015.06.026](https://doi.org/10.1016/j.str.2015.06.026); Bharat TAM, Scheres SHW. Resolving
   macromolecular structures from electron cryo-tomography data using subtomogram averaging in RELION. *Nat Protoc*
   11(11):2054-2065 (2016). [doi:10.1038/nprot.2016.124](https://doi.org/10.1038/nprot.2016.124)
8. **EMAN2 (subtomogram averaging).** Chen M, Bell JM, Shi X, Sun SY, Wang Z, Ludtke SJ. A complete data processing workflow for
   cryo-ET and subtomogram averaging. *Nat Methods* 16(11):1161-1168 (2019).
   [doi:10.1038/s41592-019-0591-8](https://doi.org/10.1038/s41592-019-0591-8)
9. **PyTom template matching (pytom-match-pick).** Chaillet ML, van der Schot G, Gubins I, Roet S, Veltkamp RC, Förster F.
   Extensive angular sampling enables the sensitive localization of macromolecules in electron tomograms. *Int J Mol Sci*
   24(17):13375 (2023). [doi:10.3390/ijms241713375](https://doi.org/10.3390/ijms241713375)
10. **TomoGuide** (practical guide for cryo-ET preprocessing and subtomogram averaging in RELION 5; the Chlamydomonas RELION
    steps follow its values where it gives them). <https://tomoguide.github.io>

## Data

11. **GroEL and GroEL/GroES subtomograms.** Förster F, Pruggnaller S, Seybert A, Frangakis AS. Classification of cryo-electron
    sub-tomograms using constrained correlation. *J Struct Biol* 161(3):276-286 (2008).
    [doi:10.1016/j.jsb.2007.07.006](https://doi.org/10.1016/j.jsb.2007.07.006)
12. **80S ribosome subtomograms (1400 particles; EMPIAR-10064; EMD-3418, EMD-3419, EMD-3420).** Khoshouei M, Pfeffer S,
    Baumeister W, Förster F, Danev R. Subtomogram analysis using the Volta phase plate. *J Struct Biol* 197(2):94-101 (2017).
    [doi:10.1016/j.jsb.2016.05.009](https://doi.org/10.1016/j.jsb.2016.05.009)
13. **Chlamydomonas reinhardtii tomograms (EMPIAR-11830).** Kelley R, Khavnekar S, Righetto RD, et al. Toward community-driven
    visual proteomics with large-scale cryo-electron tomography of *Chlamydomonas reinhardtii*. *Mol Cell* 86(1):213-230.e7
    (2026). [doi:10.1016/j.molcel.2025.11.029](https://doi.org/10.1016/j.molcel.2025.11.029)
14. **Atomic models used for visual comparison.** PDB [6SGC](https://www.rcsb.org/structure/6SGC) (rabbit 80S ribosome),
    [1AON](https://www.rcsb.org/structure/1AON) (GroEL-GroES-(ADP)7), [1XCK](https://www.rcsb.org/structure/1XCK) (apo GroEL),
    [1AEW](https://www.rcsb.org/structure/1AEW) (L-chain apoferritin).

Data sets that are used by EMPIAR identifier only: [EMPIAR-10171](https://www.ebi.ac.uk/empiar/EMPIAR-10171/) (apoferritin) and
[EMPIAR-11843](https://www.ebi.ac.uk/empiar/EMPIAR-11843/) (one tomogram).
