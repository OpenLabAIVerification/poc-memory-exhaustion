import unittest,tempfile,pathlib
from unittest.mock import patch
import capacity
class CapacityTests(unittest.TestCase):
 def test_sizing(self):
  g=1024**3;size=capacity.sizing(92*g,2*g)
  self.assertLessEqual(size+96+2*g,92*g);self.assertEqual(size%(1024**2),0)
  self.assertGreater(capacity.sizing(92*g,4*g),capacity.sizing(92*g,8*g))
  with self.assertRaises(ValueError):capacity.sizing(g,2*g)
 def test_source_guard(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   for name in ['scripts','src','cuda','configs']:(root/name).mkdir()
   for name in ['Cargo.toml','Cargo.lock']:(root/name).write_text('test')
   with patch.object(capacity,'ROOT',root):
    before=capacity.sources();(root/'src/example.rs').write_text('changed');self.assertNotEqual(before,capacity.sources())
if __name__=='__main__':unittest.main()
