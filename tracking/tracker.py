"""Detector-independent world XY constant-velocity tracker."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    streak: int = 1
    confirmed: bool = False
    @property
    def speed(self):
        return float(np.linalg.norm(self.x[2:]))

class Tracker:
    def __init__(self, acceleration_std=3., measurement_std=.5, min_hits=3, max_misses=10):
        self.q=acceleration_std**2
        self.R=np.eye(2)*measurement_std**2
        self.min_hits=min_hits; self.max_misses=max_misses
        self.tracks=[]; self.timestamp=None; self.next_id=1

    def update(self, timestamp, measurements):
        z=np.asarray(measurements,dtype=float).reshape(-1,2)
        if not np.isfinite(z).all() or not np.isfinite(timestamp): raise ValueError('Nonfinite input')
        dt=0. if self.timestamp is None else timestamp-self.timestamp
        if self.timestamp is not None and dt<=0: raise ValueError('Timestamps must increase')
        self.timestamp=timestamp
        F=np.eye(4); F[:2,2:]=np.eye(2)*dt
        G=np.vstack((np.eye(2)*dt**2/2,np.eye(2)*dt))
        H=np.eye(4)[:2]; I=np.eye(4)
        cost=np.full((len(self.tracks),len(z)),1e9)
        for i,t in enumerate(self.tracks):
            t.x=F@t.x; t.P=F@t.P@F.T+self.q*G@G.T
            e=z-t.x[:2]; S=t.P[:2,:2]+self.R
            d=np.sum(e*np.linalg.solve(S,e.T).T,axis=1)
            valid=(d<=9.21)&(np.linalg.norm(e,axis=1)<=5.)
            cost[i,valid]=d[valid]
        ii,jj=linear_sum_assignment(cost)
        matched={int(i):int(j) for i,j in zip(ii,jj) if cost[i,j]<1e9}
        used=set(matched.values()); associations={}
        for i,t in enumerate(self.tracks):
            if i not in matched:
                t.misses+=1; t.streak=0; continue
            j=matched[i]; K=np.linalg.solve(t.P[:2,:2]+self.R,t.P[:2,:]).T
            t.x+=K@(z[j]-H@t.x); A=I-K@H
            t.P=A@t.P@A.T+K@self.R@K.T
            t.hits+=1; t.streak+=1; t.misses=0
            t.confirmed=t.confirmed or t.streak>=self.min_hits
            associations[j]=t
        self.tracks=[t for t in self.tracks if t.misses<self.max_misses and (t.confirmed or t.misses==0)]
        for j in range(len(z)):
            if j in used: continue
            t=Track(self.next_id,np.r_[z[j],0.,0.],np.diag([self.R[0,0],self.R[1,1],100.,100.]),confirmed=self.min_hits<=1)
            self.next_id+=1; self.tracks.append(t); associations[j]=t
        return associations
