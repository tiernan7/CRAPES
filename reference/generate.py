"""Regenerate numerical fixtures from a clean, pinned DSD-CRNN checkout."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

PIN = '33357356719e0ff7a9431bed95d7a0deceecadc0'
SHA = '8e6255a44a459073a8accd739f7521c322c10993bc9f9a13847e9fe04b5a0957'


def generate(checkout):
    source = checkout / 'src/data/synthetic_data.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError(f'Expected the original synthetic_data.py from {PIN}')
    mod = runpy.run_path(str(source))
    Generator = mod['SyntheticDataGenerator']
    cases = {}
    for name in ['one_step', 'one_step_1latent', 'binding']:
        g = Generator('one_step' if name == 'binding' else name, noise_level=.12,
                      t_end=1., n_timepoints=6)
        if name == 'binding':
            g.partition = mod['Partition'](['A','B'], [], 'AB')
            g.composition_matrix = np.array([[1,0,1],[0,1,1]])
            # All three binary compositions are present. The upstream helper
            # assumes at least one missing species; only this no-op is supplied.
            g._add_extra_species = lambda gamma: gamma
            g.reactions = [mod['Reaction']((0,1),(2,))]
        names = g.partition.species
        x0 = np.linspace(.4,1.1,len(names))
        k = np.linspace(.7,1.2,len(g.reactions))
        c,u = g._compute_sensitivites(x0,k)
        _,fim = g._compute_fim_output(x0,k)
        idx = g.partition.output_indices[0]
        joint = name == 'binding'
        cols = slice(None) if joint else slice(len(k))
        def counts(indices):
            return {names[i]:indices.count(i) for i in sorted(set(indices))}
        spec = dict(species=names, initial=x0.tolist(), observe=[names[idx]],
                    sigma=g.noise_level,times=np.linspace(0,1,6).tolist(),
                    learn_structure=joint,composition=g.composition_matrix.tolist(),
                    reactions=[dict(reactants=counts(r.reactants),products=counts(r.products),k=ki)
                               for r,ki in zip(g.reactions,k)])
        v = np.arange(1,u[:,idx,cols].shape[1]+1,dtype=float)
        v /= np.linalg.norm(v)
        net = g._build_stoichiometric_matrix()
        if joint:
            basis = mod['null_space'](g.composition_matrix)
            delta_net = -basis @ v[len(k):].reshape(-1,len(k))
        def speed(h):
            if joint:
                # Evaluate the original sensitivity routine along the same smooth
                # structural branch, by supplying a perturbed signed matrix.
                g._build_stoichiometric_matrix = lambda: net + h*delta_net
            _,sens = g._compute_sensitivites(x0,k*np.exp(h*v[:len(k)]))
            return sens[:,idx,cols]@v/g.noise_level
        h=1e-4
        cases[name]=dict(spec=spec, output=(c[:,idx]/g.noise_level).tolist(),
                         J=(u[:,idx,cols]/g.noise_level).tolist(),F=fim[cols,cols].tolist(),
                         Avv=((speed(h)-speed(-h))/(2*h)).tolist(),
                         v=v.tolist())
    Path(__file__).with_name('original.json').write_text(json.dumps(cases,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('checkout',type=Path)
    generate(parser.parse_args().checkout)
