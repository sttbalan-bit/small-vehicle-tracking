import unittest
import numpy as np
from tracker import Tracker

def det(x,y=100,f=(1.,0.)):
    return (np.array([x,y,x+20,y+20],float),np.array(f),3)

class Tests(unittest.TestCase):
    def test_fast_motion(self):
        t=Tracker(); ids=[]
        for i in range(12): ids.extend(x.id for x in t.step([det(30*i)]))
        self.assertGreater(len(ids),5); self.assertEqual(len(set(ids)),1)

    def test_stationary(self):
        t=Tracker()
        for i in range(20): self.assertEqual(t.step([det(100+i%2)]),[])

    def test_occlusion(self):
        t=Tracker()
        for i in range(8): out=t.step([det(20*i)])
        ident=out[0].id
        for i in range(8,11): t.step([])
        self.assertEqual(t.step([det(220)])[0].id,ident)

    def test_camera_translation(self):
        t=Tracker(); M=np.array([[1.,0,12],[0,1,0]])
        for i in range(20): self.assertEqual(t.step([det(100+12*i)],M),[])

    def test_weak_recovery(self):
        t=Tracker()
        for i in range(8): out=t.step([(*det(20*i),.9)])
        ident=out[0].id
        self.assertEqual(t.step([(*det(160),.25)])[0].id,ident)

    def test_weak_no_birth(self):
        t=Tracker()
        for i in range(10): t.step([(*det(20*i),.25)])
        self.assertEqual(len(t.tracks),0)

if __name__=='__main__': unittest.main()
