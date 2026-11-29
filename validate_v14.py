import math,pickle
from odr_map import OdrMap
from route_loader import load_route_csv,build_global_path_with_maneuvers
from controller import GlobalPathController
from signal_source import RouteSignals
m=OdrMap('data/HL_FMA_VTD_LivingLab_clean.xodr')
b=build_global_path_with_maneuvers(m,load_route_csv('data/route_pretest_14.csv'))
p,man,rids,grades,lanes,counts,edges,curv,side,ok,own,adj=b
g=GlobalPathController(p,maneuvers=man,road_ids=rids,grades=grades,lanes=lanes,lane_counts=counts,road_edges=edges,curvatures=curv,own_side=side,change_ok=ok,own_lane=own,adjacent=adj)
st=RouteSignals(m,g,None).stops
assert {132,194,191,213}.issubset({q[1] for q in st})
assert 214 not in {q[1] for q in st}
assert all(math.isfinite(x) for pt in p for x in pt)
ds=[math.dist(a[:2],b[:2]) for a,b in zip(p,p[1:])]
print('Path',len(p),'maneuvers',len(man),'max step',max(ds),'signals',[x[1] for x in st])
pickle.dump((m,g,st),open('/tmp/controller_validation_map.pkl','wb'))
assert max(ds)<3.1, 'New discontinuity in route'
