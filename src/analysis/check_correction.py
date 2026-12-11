"""CPU algebra checks on constructed probabilities. Not LLM evidence or a new theorem."""
import json,math,random,unittest
from pathlib import Path

def renormalize(p,allowed):
 z=sum(p[i] for i in allowed)
 if z<=0:raise ValueError('No permitted probability mass')
 return {i:p[i]/z for i in allowed},z

def report():
 # Full label paths: A=(a,x), B=(b,y). Terminal suffix is forced by each label trie branch.
 p_root={'a':.6,'b':.4};a={'x':.1,'other':.9};b={'y':.9,'other':.1}
 qa,za=renormalize(a,['x']);qb,zb=renormalize(b,['y'])
 local={'A':p_root['a']*qa['x'],'B':p_root['b']*qb['y']}
 raw={'A':p_root['a']*a['x'],'B':p_root['b']*b['y']}
 global_conditioned={k:v/sum(raw.values()) for k,v in raw.items()}
 recovered={'A':local['A']*za,'B':local['B']*zb}
 # Same conditional prediction can conceal radically different legal mass.
 q1,z1=renormalize({'A':.9,'B':.1,'outside':0.},['A','B'])
 q2,z2=renormalize({'A':.009,'B':.001,'outside':.99},['A','B'])
 return dict(status='constructed algebraic examples; no LLM call or empirical calibration claim',
  local_tree=local,raw_complete_label_likelihood=raw,globally_conditioned=global_conditioned,
  undo_local_mask=recovered,rank_reversal={'local_winner':max(local,key=local.get),'global_winner':max(global_conditioned,key=global_conditioned.get)},
  identical_postmask_scores={'first':q1,'second':q2,'first_legal_mass':z1,'second_legal_mass':z2},
  interpretation=['Multiplying back every path normalizer recovers the existing raw sequence likelihood exactly.',
   'Locally normalized trie probabilities need not equal global conditioning on complete legal strings.',
   'Post-mask scores alone cannot identify probability mass removed by the mask.',
   'None of these algebraic identities estimates correctness risk or establishes calibration.'])

class Checks(unittest.TestCase):
 def test_path_cancellation(self):
  rng=random.Random(20261211)
  for _ in range(1000):
   q_path=raw_path=z_path=1.
   for step in range(rng.randint(1,12)):
    p={str(i):rng.random()+1e-6 for i in range(8)};total=sum(p.values());p={i:v/total for i,v in p.items()}
    allowed=list(p)[:rng.randint(1,8)];chosen=allowed[rng.randrange(len(allowed))]
    q,z=renormalize(p,allowed);q_path*=q[chosen];raw_path*=p[chosen];z_path*=z
   self.assertTrue(math.isclose(q_path*z_path,raw_path,rel_tol=1e-12,abs_tol=1e-30))
 def test_local_and_global_not_interchangeable(self):
  r=report();self.assertEqual(r['rank_reversal'],{'local_winner':'A','global_winner':'B'})
  for k in ['A','B']:self.assertAlmostEqual(r['undo_local_mask'][k],r['raw_complete_label_likelihood'][k])
 def test_postmask_only_nonidentifiability(self):
  r=report()['identical_postmask_scores']
  for k in ['A','B']:self.assertAlmostEqual(r['first'][k],r['second'][k])
  self.assertNotEqual(r['first_legal_mass'],r['second_legal_mass'])
 def test_no_calibration_guarantee_from_scores_alone(self):
  # Two constructed worlds with identical model scores and opposite outcomes.
  confidence=[.9]*20
  world_a=['A']*20;world_b=['B']*20;prediction=['A']*20
  self.assertEqual(confidence,[.9]*20)
  risk_a=sum(p!=y for p,y in zip(prediction,world_a))/20
  risk_b=sum(p!=y for p,y in zip(prediction,world_b))/20
  self.assertEqual((risk_a,risk_b),(0.,1.))
 def test_empty_mass_rejected(self):
  with self.assertRaises(ValueError):renormalize({'A':0.,'outside':1.},['A'])

if __name__=='__main__':
 Path(__file__).with_name('algebra_results.json').write_text(json.dumps(report(),indent=2))
 unittest.main(verbosity=2)
