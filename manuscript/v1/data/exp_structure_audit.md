<!-- Independent audit of 20 rows of data/exp_structure.csv against the original sources (2026-11-23). Row numbers are line numbers in that CSV at the time of the audit; verdicts are also recorded in its `checked` column. -->

# Audit of literature values (claims 1–20)

Summary: VERIFIED 18, PARTIAL 1 (claim 16), MISMATCH 0, NOT ACCESSIBLE 1 (claim 3). Claim 19 is VERIFIED for the percentages, but the crystalline reference density could not be checked.

Sources opened this session are listed for each claim. "AM" means accepted manuscript. A few verifications rest on the abstract only; those are marked as such.

---

1. **VERIFIED.** Hosokawa et al., JPSJ 93, 014601 (2024)
   - Source: AM on NIMS MDR (mdr.nims.go.jp, found via OpenAlex).
   - Table II, row x = 0.40, "Present": `0.40 | rAsAs 0.240 | rAsSe 0.241 | rSeSe 0.238 | NAsAs 0.48 | NAsSe 2.54 | NAs 3.02 | NSeAs 1.69 | NSeSe 0.35 | NSe 2.04 | Present` (r in nm).
   - Cutoff: "To discuss partial coordination numbers and bond angles, atomic bonds are again defined as interatomic distances below 0.28 nm, where the first and second peaks in the gij(r) functions are well separated."
   - Sample and method: "Bulk AsxSe1−x glass samples with x = 0.20, … 0.40 were prepared by quenching the melts in silica ampoules." The analysis used AXS, XRD and ND with RMC.
   - Caveat: the RMC used "2) weak 8 − N connectivities, and 3) weak bond angle constraint of 100° around As atoms". So NAs ≈ 3 and NSe ≈ 2 are partly shaped by the constraints.

2. **VERIFIED.** Alderman et al., JPCM 27, 455104 (2015)
   - Source: publisher-typeset reprint on lptmc.jussieu.fr. The HAL copy is behind an anti-bot wall, and OSTI has no file.
   - Table 3, row r1: `r1 | B-O | Intratriangle | 3 | 1 | 1.3765 | -`.
   - Note: Table 3 is a geometric description table. Its caption reads "Distances rj refer to the special case where B-O-B bond angle β = 120°, and the torsion angle φ = 0".
   - 1.3765 Å equals the paper's experimental fit evaluated at 298 K. Fig. 5 gives "rBO = 1.375(3) + 5.1(2) × 10−6 T (K)", which yields 1.3765 Å at 298 K. The paper does not state this derivation explicitly.

3. **NOT ACCESSIBLE.** Alderman, J. Chem. Phys. 162, 054502 (2025), Table III
   - What I tried:
     - pubs.aip.org: curl returned 403. The WebFetch redirect to the Silverchair CDN was denied by the permission system.
     - PMC and Europe PMC: not deposited.
     - STFC ePubs record 60103836: metadata only, no file. It does list a CC BY 4.0 license.
     - OSTI: no record. arXiv: no preprint.
   - The Crossref abstract does not give a mean B–O bond length. It does give "αBO = 4.1(3) ppm K−1" and "rBB = 2.430(1) Å in B2O3 glass".
   - The value 1.3741(2) Å is unverified.

4. **VERIFIED.** Alderman et al. 2015, Table 2 (same reprint as claim 2)
   - Table 2, first-principles block, row 298 K: `TXRD 298 | ρ 1.81 | f^b (%) 64 | TMD 300 | ρMD 1.84 | fMD 75 …`. The value 64 repeats in every 298 K row; the MD f values are 75, 61 and 22.
   - Footnote b: "Calculated from Walrafen et al's equation (2) [7] (figure 1, equation (10))."
   - Note: 64% is not measured in this paper. It comes from an empirical Raman-based formula (Walrafen 1980).

5. **VERIFIED.** Umari & Pasquarello, PRL 95, 137401 (2005)
   - Source: publisher PDF on EPFL Infoscience.
   - Abstract: "From the analysis of Raman and 11B NMR spectra, we yield consistently for both probes a fraction f of ∼0.75." The repository metadata reads "similar to 0.75".
   - Body: "Using the experimental spectra from Ref. [23], we arrived at a fraction f of 0.77." Conclusion: "we provided multiple evidences supporting a value of f ≈ 0.75".
   - Nature of the value: this is not a direct experimental measurement. It is a first-principles (DFT-MD) analysis, where calculated Raman activities and NMR shift–angle relations are applied to experimental spectra.
   - The model structure itself had only f = 9.4%: "the fraction f in our model (9.4%) significantly differs from the experimental value."

6. **VERIFIED (abstract only).** Hung et al., J. Solid State Chem. 182, 2402 (2009)
   - Source: Warwick WRAP record 6369. The full text is restricted there and the paper is closed access.
   - Abstract: "In addition, the fraction of boron atoms, f, which reside in the boroxol rings has been measured for this sample as f = 0.73+/-0.01."
   - Method: 11B DOR and MQ-DOR NMR.

7. **VERIFIED.** Holmström et al., JNCS (2016)
   - Source: AM on OSTI (purl 1241460), titled "Dependence of short and intermediate-range order on preparation in experimental and modeled pure a-Si".
   - Table 2, as-implanted row: `As-Implanted | 16.61±0.06 | 2.287±0.008 | 0.982±0.003 | 3.7±0.3 | 110.0±1.0 | 10.2±0.1`.
   - Table 2, relaxed row: `Relaxed Implanted | … 2.290±0.012 | 0.984±0.005 | 3.9±0.3 | 111.0±0.6 | 9.6±0.2`.
   - CN method: "Coordination numbers were measured by integrating each RDF between the limits of 2.1 Å and 3.0 Å."
   - Notes:
     - The density in Table 2 comes from EELS plasmon analysis. The volumetric value is quoted separately as "2.287±0.003 g/cm3 [83]".
     - The RDFs are from electron diffraction.
     - Raman Table 1 gives a different Δθ for the as-implanted sample (10.8±0.1°). Be careful which method the table row intends.

8. **VERIFIED (abstract only, plus a secondary source).** Laaziri et al., PRB 60, 13520 (1999)
   - The APS page is behind a Cloudflare challenge (403). The abstract was read via OpenAlex, which mirrors the publisher abstract.
   - Abstract: "The first-shell coordination number increases from 3.79 to 3.88 upon thermal annealing at 600 °C, whereas that of crystalline Si … is 4.0."
   - Holmström 2016 (claim 7), citing Laaziri, agrees: "3.79 ± 0.01 and 3.88 ± 0.01, respectively [22]".

9. **VERIFIED.** Neuefeind & Liss (arXiv chem-ph/9603004; PDF and TeX source)
   - TeX Table 1: `SiO$_2$&1.605$^3$&.0493$^3$&148.3&7.5&109.47$^1$&4.2$^3$&27`.
   - Footnote 3: "Not refined, taken from reference [3]", where [3] = "D. I. Grimley, A. C. Wright and R. N. Sinclair, J. Non-Cryst. Sol. 119 (1990) 49".
   - Text: "The best agreement with the experiment is reached with α0 = 148.3°, σ = 7.5° and σδ = 27°."
   - Notes:
     - α0 and σ are parameters of a Monte Carlo model fitted to combined X-ray and neutron difference data.
     - Only the arXiv version was checked, not the Ber. Bunsenges. print version.
     - Secondary-source discrepancy: Petkov 2000 (claim 11) quotes Grimley's Si–O as 1.609(4) Å, not 1.605 Å. I could not open the Grimley original.

10. **VERIFIED (abstract only).** Srivastava et al., PRB 98, 134202 (2018)
    - APS pages and the APS accepted-manuscript link returned 403. The HAL record has no file.
    - The abstract was read via OpenAlex and the first author's publication page: "we determine a Si-O-Si bond angle distribution in silica glass as having a mean at 147.8°, a mode at 147°, and a standard deviation of 10.7°."
    - Note: this is a 29Si 2D J-resolved MAS NMR inversion. It depends on model shift and J–structure relations.

11. **VERIFIED.** Petkov et al., PRL 85, 3436 (2000) (arXiv cond-mat/0007490)
    - "The first peak in the PDF for SiO2 glass is positioned at 1.61(1) Å and is very sharp."
    - "The present results are in rather good agreement with those of Grimley et al. (Si-O = 1.609(4) Å; Z = 3.85(16) and <u2>1/2 = 0.047(4) Å) obtained by time-of-flight neutron diffraction experiments [14]."
    - The same paper gives Si–O Z = 4.0(1) from high-energy XRD.

12. **VERIFIED.** Pickup et al., JPCM 19, 415116 (2007)
    - Source: publisher PDF on Kent KAR 37656.
    - Table 1, (Na2O)0.5(P2O5)0.5 block (density 2.47): `P–BO | 1.61 | 2.0 | 0.048`.
    - Stated errors: "±0.02 Å in R, ±15% in N".
    - Note: the (CaO)0.5 and (CaO)0.4(Na2O)0.1 glasses give P–BO = 1.60 Å.

13. **VERIFIED.** Soignard et al., JPCB (2020)
    - Source: AM/ASAP on OSTI (purl 1604982).
    - "As expected, the TX(r) at ambient pressure is very similar to the reported results. The peak at 2.28 Å corresponds to As−S first neighbors."
    - Note: in the high-pressure peak fits, As–S comes out at 2.27 ± 0.01 Å.

14. **VERIFIED.** Khanna & Fábián, ACS Omega (2024) (PMC11112585)
    - Table 2, glass column: "3.53 (1.50–2.22)". The column header reads "Te-O co-ordination in glass (±0.01)".
    - Text: "the Te-O co-ordination number is found to be 3.33 in the TeO2 melt and 3.53 in the TeO2 glass."
    - Note: the CN comes from an RMC model of HEXRD data and depends strongly on rmax. The same table gives 3.95 at 2.36 Å and 3.99 at 2.41 Å.

15. **VERIFIED.** Yuan et al., JPCB 125, 13057 (2021)
    - Source: publisher PDF on NSF PAR (purl 10318372).
    - Table 2 ("77Se NMR Parameters Used for Simulation of 77Se Isotropic NMR Line Shapes"), Se−Se−P block, P50Se50 column: δiso 759, width 155, "relative fraction (±5%)" **16**.
    - For P50Se50 there is no Se–Se–Se entry, and P–Se–P = 75 plus 9* (the P4Se3 site).
    - Note: this is a fraction of Se sites from NMR line-shape simulation, ±5%.

16. **PARTIAL.** Cormier et al., C. R. Géoscience 354 (S1), 15–34 (2022)
    - Source: open-access PDF.
    - Quote: "Ca–O PPDFs shows a similar behavior than the Mg–O ones with increasing temperature: shortening of the average Ca–O bond length from 2.30 ± 0.02 Å to 2.25 ± 0.01 Å" (glass to liquid). This appears in section 5.4, which opens "analysis of EPSR models indicate…".
    - Why PARTIAL:
      - The value comes from EPSR model partial PDFs.
      - It is stated for the Ca-bearing glasses of the MgSiO3–CaSiO3 join generally, not for CaSiO3 (CMS50.00) specifically. Supplementary Fig. S7b is a plot only, with no per-composition number.
      - The directly measured total-PDF Ca–O peak is different: "Ca–O (2.40 Å)" in D(r), and "clearly distinguished at 2.38 Å in DX(r)".
    - Do not label 2.30 Å as a CaSiO3-specific experimental peak position.

17. **VERIFIED (abstract only).** Ridgway et al., J. Appl. Phys. 83, 4610 (1998)
    - Abstract via Crossref: "the coordination numbers about both Ga and As atoms in the amorphous phase decreased to ∼3.85 atoms from the crystalline value of four."
    - Method: EXAFS on ion-implanted a-GaAs.

18. **VERIFIED.** Snead et al., J. Nucl. Mater. (2016)
    - Source: AM on OSTI (purl 1235847), titled "Dimensional Isotropy of 6H and 3C SiC Under Neutron Irradiation".
    - Abstract: "Above ~0.9 x10^25 n/m2 (E>0.1 MeV) all SiC materials became amorphous with an identical swelling: a 11.7% volume expansion, lowering the density to 2.84g/cm3."
    - Body: "~11.7% volume expansion (2.84 g/cm3)", measured by density-gradient column.

19. **VERIFIED for the percentages; crystalline density NOT ACCESSIBLE.** Heera et al., APL 70, 3531 (1997)
    - Abstract via Crossref and the HZDR repository record Publ-831: "The density of the as-amorphized SiC is about 12% less than that of the crystalline material… Low-temperature annealing leads to the formation of relaxed amorphous SiC with a density about 7% below the crystalline one."
    - Sample: 2 MeV Si+ implantation into single-crystal 6H-SiC; density measured by X-ray reflectometry.
    - The full text is paywalled (AIP), so the crystalline reference density could not be confirmed.

20. **VERIFIED (abstract only).** Custer et al., APL 64, 437 (1994)
    - Abstract via Crossref: "amorphous Si was determined to be 1.8±0.1% less dense than crystalline Si (4.90×10^22 atom/cm3 at 300 K). Both relaxed and unrelaxed amorphous Si show identical densities within experimental error (<0.1% density difference)."
    - Method: MeV Si implants and profilometry step heights.
