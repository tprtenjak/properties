#!/usr/bin/env python
'''Validation of rhf_dmpt_ao.py and rhf_dmpt_mo.py against pyscf-properties (pyscf.prop.nmr.rhf).

    PYSCF_EXT_PATH=/path/to/pyscf-properties python test_dmpt_nmr.py

Every test compares the full shielding tensors (all atoms, 9 components) and reports
max |sigma - sigma_ref| in ppm.'''
import os
import sys
import numpy
from pyscf import gto, scf
from pyscf.prop import nmr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyscf.prop.nmr import rhf_dmpt_ao                                   # noqa: E402
from pyscf.prop.nmr import rhf_dmpt_mo                                   # noqa: E402

TOL = 1e-11                                          # Krylov tolerance, reference and DMPT


def reference(mf, gauge_orig=None, cphf=True):
    o = nmr.RHF(mf)
    o.conv_tol = TOL
    o.max_cycle_cphf = 100
    o.gauge_orig = gauge_orig
    o.cphf = cphf
    return numpy.asarray(o.kernel())


def run(obj, gauge_orig=None, cphf=True):
    obj.conv_tol = TOL
    obj.gauge_orig = gauge_orig
    obj.cphf = cphf
    return obj.kernel()


MOLS = {
    'H2O 6-31G*': dict(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='6-31g*'),
    'HF def2-TZVP': dict(atom='F 0 0 0; H 0 0 .917', basis='def2-tzvp'),
    'CH3F cc-pVDZ': dict(atom='C 0 0 0; F 0 0 1.383; H 1.027 0 -.363; H -.513 .889 -.363; H -.513 -.889 -.363',
                         basis='cc-pvdz'),
    'HI def2-SVP (ECP on I)': dict(atom='I 0 0 0; H 0 0 1.609', basis='def2-svp', ecp='def2-svp'),
}

rows = []
worst = 0.0
for name, kw in MOLS.items():
    mol = gto.M(verbose=0, **kw)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    for gauge in (None, (0.1, -0.2, 0.3)):
        for cphf in (True, False):
            ref = reference(mf, gauge, cphf)
            tag = f'{name:24s} {"GIAO" if gauge is None else "common gauge":12s} {"coupled" if cphf else "uncoupled":9s}'
            for m in ('sos', 'sylvester', 'tc2', 'hpcp'):
                err = abs(run(rhf_dmpt_ao.NMR(mf, method=m), gauge, cphf) - ref).max()
                worst = max(worst, err)
                rows.append(f'{tag} AO {m:9s} max|dsigma| {err:.1e} ppm')
            for m in ('tc2', 'hpcp'):
                err = abs(run(rhf_dmpt_mo.NMR(mf, method=m), gauge, cphf) - ref).max()
                worst = max(worst, err)
                rows.append(f'{tag} MO {m:9s} max|dsigma| {err:.1e} ppm')
print('\n'.join(rows))
print(f'\nexact routes: worst max|dsigma| = {worst:.1e} ppm')

# density fitting (MO-DMPT) against exact, and against PySCF with a DF ground-state object
print('\nDF errors (MO-DMPT, PySCF default auxiliary basis):')
for name, kw in MOLS.items():
    mol = gto.M(verbose=0, **kw)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    ref = reference(mf)
    s_all = run(rhf_dmpt_mo.NMR(mf).density_fit())
    s_k = run(rhf_dmpt_mo.NMR(mf).density_fit(h10=False))
    # PySCF route with DF response: pyscf-properties on a DF mean-field object (response only)
    mfd = scf.RHF(mol).density_fit()
    mfd.__dict__.update({k: getattr(mf, k) for k in ('mo_coeff', 'mo_energy', 'mo_occ', 'converged', 'e_tot')})
    s_pyscf_df = reference(mfd)
    print(f'{name:24s} DF K + DF h10 {abs(s_all - ref).max():.1e}   DF K only {abs(s_k - ref).max():.1e}   '
          f'PySCF nmr.RHF(DF mf) {abs(s_pyscf_df - ref).max():.1e} ppm')

# AO-DMPT on a DF mean-field object (G[D1] through mf.gen_response) against pyscf-properties on it
mol = gto.M(verbose=0, **MOLS['H2O 6-31G*'])
mfd = scf.RHF(mol).density_fit().run(conv_tol=1e-12)
print(f'\nAO hpcp on DF mf vs nmr.RHF(DF mf): {abs(run(rhf_dmpt_ao.NMR(mfd)) - reference(mfd)).max():.1e} ppm')

# registration does not replace the standard class
mf = scf.RHF(mol).run()
print('mf.NMR_AODMPT, mf.NMR_MODMPT:', type(mf.NMR_AODMPT()).__module__, type(mf.NMR_MODMPT()).__module__)
