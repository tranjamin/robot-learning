"""Shared collision time cost for single- and multi-duck racing; ground contact is free."""
import numpy as np
import mujoco
from .constants import CTRL_DT
from .vienna_terrain import TRACK


class ContactCosts:
    def __init__(self,model,adrs):
        self.adrs=list(adrs)
        self.dofs=[int(model.jnt_dofadr[model.body_jntadr[a.trunk]]) for a in adrs]
        roots={a.trunk:k for k,a in enumerate(adrs)}
        self.owners=np.array([roots.get(int(model.body_rootid[b]),-1) for b in model.geom_bodyid])
        self.city=np.array([(model.geom(i).name or '').startswith('city_') for i in range(model.ngeom)])
        self.previous=np.zeros(len(adrs),bool)
        self.quiet_steps=np.full(len(adrs),10,dtype=int)
        self.total=np.zeros(len(adrs));self.events=np.zeros(len(adrs),int)
        self.lane_penalty=np.zeros(len(adrs));self.lane_violation_frames=np.zeros(len(adrs),int)
        self.takedowns=np.zeros(len(adrs),int);self.takedown_penalty=np.zeros(len(adrs))
        self.last_duck_attacker=np.full(len(adrs),-1,dtype=int)
        self.last_duck_hit_t=np.full(len(adrs),-1e9)
        self.max_force=np.zeros(len(adrs));self.max_penetration=0.

    def record_fall(self,victim,t_now):
        attacker=int(self.last_duck_attacker[victim])
        window=float(TRACK['penalties'].get('takedown_window_s',4.0))
        if 0<=attacker<len(self.total) and attacker!=victim and (float(t_now)-float(self.last_duck_hit_t[victim]))<=window:
            pen=float(TRACK['penalties'].get('takedown_seconds_per_fall',15.0))
            self.takedowns[attacker]+=1
            self.takedown_penalty[attacker]+=pen
            self.total[attacker]+=pen
            return attacker
        return -1

    def step(self,model,data,offtrack=None,active=None,out_of_lane=None):
        n=len(self.total);flags=np.zeros(n,int);impulse=np.zeros(n);peak=np.zeros(n)
        enabled=np.ones(n,bool) if active is None else np.asarray(active,dtype=bool)
        lane_viol=np.zeros(n,bool) if out_of_lane is None else np.asarray(out_of_lane,dtype=bool)
        for index,c in enumerate(data.contact):
            g1,g2=int(c.geom1),int(c.geom2);a,b=int(self.owners[g1]),int(self.owners[g2])
            if not ((a>=0 and self.city[g2]) or (b>=0 and self.city[g1]) or (a>=0 and b>=0 and a!=b)):continue
            force=np.zeros(6);mujoco.mj_contactForce(model,data,index,force);strength=float(np.linalg.norm(force[:3]))
            if strength<1e-6:continue
            for k,other in [(a,b),(b,a)]:
                if k<0:continue
                flags[k]|=2 if other>=0 else 1;impulse[k]+=strength*CTRL_DT;peak[k]=max(peak[k],strength)
            if a>=0 and b>=0 and a!=b:
                if lane_viol[a]!=lane_viol[b]:
                    att,vic=(a,b) if lane_viol[a] else (b,a)
                else:
                    pa=data.qpos[self.adrs[a].free:self.adrs[a].free+2];pb=data.qpos[self.adrs[b].free:self.adrs[b].free+2]
                    va=data.qvel[self.dofs[a]:self.dofs[a]+2];vb=data.qvel[self.dofs[b]:self.dofs[b]+2]
                    att,vic=(a,b) if float(np.dot(va-vb,pb-pa))>=0.0 else (b,a)
                self.last_duck_attacker[vic]=att;self.last_duck_hit_t[vic]=float(data.time)
            self.max_penetration=max(self.max_penetration,float(max(0,-c.dist)))
        new=(flags>0)&(self.quiet_steps>=10)
        self.quiet_steps=np.where(flags>0,0,self.quiet_steps+1)
        self.events+=new&enabled;self.previous=flags>0
        rules=TRACK['penalties']
        penalty=new*rules['contact_seconds_per_event']+impulse*rules['contact_seconds_per_ns']
        if offtrack is not None:penalty+=np.asarray(offtrack)*CTRL_DT*rules['offtrack_seconds_per_second']
        if out_of_lane is not None:
            lp=lane_viol*CTRL_DT*rules.get('lane_violation_seconds_per_second',1.0)*enabled
            self.lane_penalty+=lp
            self.lane_violation_frames+=(lane_viol&enabled).astype(int)
            penalty+=lp
            flags=np.where(lane_viol&enabled,flags|4,flags)
        penalty*=enabled
        self.total+=penalty;self.max_force=np.maximum(self.max_force,peak*enabled)
        return flags,impulse,penalty
