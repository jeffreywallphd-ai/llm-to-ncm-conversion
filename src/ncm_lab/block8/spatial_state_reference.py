"""Independent bounded FP64 reconstruction from public topology and stored scalars."""

import numpy as np

from ncm_lab.embedded.relation_input import PublicGraph


class StateReference:
    def __init__(self, coefficients, charge):
        self.coefficients = np.asarray(coefficients,dtype=np.float64)
        if self.coefficients.shape != (5,) or not np.isfinite(self.coefficients).all() or not callable(charge):
            raise ValueError("five finite stored coefficients and a bounded reconstruction meter are required")
        self.charge = charge
        self.cache = {}
        self.cache_bytes = 0

    def states(self, graph):
        key = graph.identity()
        if key in self.cache:
            return self.cache[key]
        count = len(graph.vertices)
        seeds = (graph.anchors[0],graph.source) if graph.kind=="maze" else (graph.source,)
        needed = len(seeds)*count*(8+8+70)
        if len(self.cache)>=6000 or self.cache_bytes+needed > 256*1024**2:
            raise ValueError("the finite independent public-state cache is exhausted")
        self.charge(state_reconstructions=1,state_reference_dense_terms=70*len(seeds)*count*count,
                    scalar_reductions=14*70*len(seeds)*count)
        incidence = np.zeros((count,count),dtype=bool)
        for left,right,_ in graph.edges:
            incidence[right,left] = True
        current = np.zeros((len(seeds),count),dtype=np.float64)
        current[np.arange(len(seeds)),seeds] = 1
        hits = np.full(current.shape,71,dtype=np.int64)
        hits[current.astype(bool)] = 0
        history = np.empty((70,len(seeds),count),dtype=bool)
        a = self.coefficients[:3]
        for step in range(70):
            neighbors = np.where(incidence[None,:,:],current[:,None,:],0.).max(axis=-1)
            following = a[0]+a[1]*(2*current-1)+a[2]*(2*neighbors-1)
            current = (following>0).astype(np.float64)
            history[step] = current.astype(bool)
            hits[(hits==71)&history[step]] = step+1
        result = dict(states=current,hits=hits,history=history)
        self.cache[key] = result
        self.cache_bytes += needed
        return result

    def read(self, graph):
        if graph is None:
            return dict(spatial=np.zeros((8,7)),interpolation=np.zeros((8,7)),
                        states=np.empty(0),hits=np.empty(0,dtype=np.int64),history=np.empty(0,dtype=bool),
                        attention=None,locations=None,distance=None)
        if not isinstance(graph,PublicGraph):
            raise ValueError("independent state reconstruction requires a parsed public graph")
        result = self.states(graph)
        spatial,interpolation = np.zeros((8,7)),np.zeros((8,7))
        if graph.kind=="graph":
            spatial[:,5:] = result["states"][0,list(graph.anchors)]
            interpolation[:] = spatial
            return dict(result,spatial=spatial,interpolation=interpolation,attention=None,locations=None,distance=None)
        self.charge(scalar_reductions=80*9*len(graph.vertices))
        hits = result["hits"]
        distance = int(hits[0,graph.source])
        times = np.arange(graph.offset,graph.offset+9,dtype=np.int64)
        query = np.minimum(times,distance)
        first = (hits[0][None,:]-query[:,None]).astype(np.float64)**2
        second = (hits[1][None,:]-(distance-query)[:,None]).astype(np.float64)**2
        scores = self.coefficients[3]*first+self.coefficients[4]*second
        exponentials = np.exp(scores-scores.max(axis=1,keepdims=True))
        attention = exponentials/exponentials.sum(axis=1,keepdims=True)
        coordinates = np.asarray(graph.vertices,dtype=np.float64)
        coordinates -= (coordinates.max()+1)/2
        locations = attention @ coordinates
        start,goal = coordinates[graph.anchors[0]],coordinates[graph.source]
        straight = start+(goal-start)*query[:,None]/max(1,distance)
        if distance==0:
            straight[:] = goal
        spatial[:,:2],spatial[:,2:4] = locations[:-1],locations[1:]
        interpolation[:,:2],interpolation[:,2:4] = straight[:-1],straight[1:]
        spatial[:,4] = times[:-1]>=distance
        interpolation[:,4] = spatial[:,4]
        if not all(np.isfinite(value).all() for value in (scores,attention,spatial,interpolation)):
            raise ValueError("the independently reconstructed state produced a nonfinite value")
        return dict(result,spatial=spatial,interpolation=interpolation,attention=attention,locations=locations,distance=distance)
