"""HOMFLY polynomials, projection geometry, local curves and direction averages."""


# Model
from dataclasses import dataclass
import sympy as sp

a,z=sp.symbols('a z')
delta=(a-a**-1)/z


class StateBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Crossing:
    first: int
    second: int
    over: int
    sign: int


@dataclass(frozen=True)
class Diagram:
    successor: tuple
    crossings: tuple

    def validate(self):
        if not isinstance(self.successor,tuple) or not isinstance(self.crossings,tuple):raise ValueError("diagram fields must be tuples")
        n=len(self.successor)
        if n==0:raise ValueError('empty diagrams are not normalized here')
        destinations=[i for i in self.successor if i is not None]
        if any(type(i) is not int or i<0 or i>=n for i in destinations):raise ValueError('invalid successor')
        if len(destinations)!=len(set(destinations)):raise ValueError('multiple incoming edges')
        occurrences=[]
        for c in self.crossings:
            if not isinstance(c,Crossing) or any(type(v) is not int or not 0 <= v < n for v in (c.first,c.second,c.over)) or type(c.sign) is not int:
                raise ValueError("invalid crossing indices/sign")
            if c.sign not in (-1,1) or c.over not in (c.first,c.second) or c.first==c.second:
                raise ValueError('invalid crossing')
            for node in (c.first,c.second):
                if node not in destinations or self.successor[node] is None:raise ValueError('crossing at an endpoint')
            occurrences.extend((c.first,c.second))
        if len(occurrences)!=len(set(occurrences)):raise ValueError('reused crossing occurrence')


def trace_components(successor, starts=None):
    """Follow the current smoothed graph; do not reuse a static crossing list."""
    incoming={x for x in successor if x is not None}
    heads=sorted(set(range(len(successor)))-incoming)
    if starts is not None:
        if set(starts)!=set(heads) or len(starts)!=len(heads):raise ValueError('starts must permute the open heads')
        heads=list(starts)
    seen=set();components=[]
    for start in heads+list(range(len(successor))):
        if start in seen:continue
        chain=[];node=start
        while node is not None and node not in seen:
            seen.add(node);chain.append(node);node=successor[node]
        if node is not None and node!=start:raise ValueError('graph joins a previously traversed component')
        components.append((tuple(chain),node==start))
    return components


# Geometry
from dataclasses import dataclass
from numbers import Integral
import numpy as np


class DegenerateProjection(ValueError):
    """The projection cannot define a generic, transverse crossing."""


class NoInteriorCrossing(ValueError):
    """The projected infinite lines do not cross inside both segments."""


def unit_normal(direction):
    v = np.asarray(direction, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError('direction must contain three finite coordinates')
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length == 0:
        raise ValueError('direction must have a finite, nonzero norm')
    return v / length


def sample_sphere_directions(count, *, seed):
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError('count must be a positive integer')
    if isinstance(seed,bool) or not isinstance(seed,Integral) or seed < 0:
        raise ValueError('seed must be an explicit nonnegative integer')
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    vectors = rng.standard_normal((count, 3))
    lengths = np.linalg.norm(vectors, axis=1)
    while np.any(lengths == 0):
        mask = lengths == 0
        vectors[mask] = rng.standard_normal((int(mask.sum()), 3))
        lengths[mask] = np.linalg.norm(vectors[mask], axis=1)
    return vectors / lengths[:, None]


def project_with_direction(coords, direction):
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError('coords must be a finite N by 3 array')
    v = unit_normal(direction)
    return coords - np.outer(coords @ v, v)


@dataclass(frozen=True)
class CrossingDepth:
    parameter_a: float
    parameter_b: float
    depth_difference: float

    @property
    def a_is_over(self):
        return self.depth_difference > 0


def crossing_depth(a0, a1, b0, b1, direction, *, tolerance=1e-10):
    """Resolve an interior transverse crossing along the given normal.

    Positive depth_difference means A is farther along the normal than B.
    Endpoint and zero-depth events are explicit degeneracies, not underpasses.
    """
    if not np.isfinite(tolerance) or tolerance <= 0 or tolerance >= 0.5:
        raise ValueError('tolerance must be finite and between 0 and 0.5')
    pts = np.asarray([a0, a1, b0, b1], dtype=float)
    if pts.shape != (4, 3) or not np.all(np.isfinite(pts)):
        raise ValueError('endpoints must be four finite 3D points')
    a0, a1, b0, b1 = pts
    v = unit_normal(direction)
    da, db = a1-a0, b1-b0
    la, lb = np.linalg.norm(da), np.linalg.norm(db)
    if la == 0 or lb == 0:
        raise DegenerateProjection('zero-length segment')
    matrix = np.column_stack((da, -db, -v))
    if abs(np.linalg.det(matrix)) <= tolerance * la * lb:
        raise DegenerateProjection('projected segments are not transverse')
    t, s, h = np.linalg.solve(matrix, b0-a0)
    if t < -tolerance or t > 1+tolerance or s < -tolerance or s > 1+tolerance:
        raise NoInteriorCrossing('intersection falls outside a segment')
    if min(t, 1-t, s, 1-s) <= tolerance:
        raise DegenerateProjection('crossing at or near an endpoint')
    if abs(h) <= tolerance * max(la, lb):
        raise DegenerateProjection('crossing has zero or unresolved depth')
    return CrossingDepth(float(t), float(s), float(h))


# Traversal
from dataclasses import dataclass
from numbers import Integral
import sympy as sp


@dataclass(frozen=True)
class TraversalAudit:
    polynomial: object
    leaves: tuple
    template: tuple
    convention: str = 'explicit_node_priority'


def endpoint_cycle_orbits(original_pairs, current_pairs):
    """Compute Seg(e)=Orb_(HL o J)(e) union Orb_(HL o J)(HL(e))."""
    def involution(pairs):
        mapping={}
        for u,v in pairs:
            if u==v or u in mapping or v in mapping:
                raise ValueError('not a disjoint endpoint pairing')
            mapping[u]=v;mapping[v]=u
        return mapping
    hl,j=involution(original_pairs),involution(current_pairs)
    if set(hl)!=set(j):raise ValueError('endpoint sets differ')
    def orbit(start):
        seen=set();node=start
        while node not in seen:
            seen.add(node);node=hl[j[node]]
        return seen
    seen=set();cycles=[]
    for e in sorted(hl):
        if e in seen:continue
        cycle=orbit(e)|orbit(hl[e])
        if cycle & seen:raise ValueError('segment cycles are not disjoint')
        seen |= cycle;cycles.append(tuple(sorted(cycle)))
    return tuple(cycles)


def trace_sta_branches(diagram, *, template_order, max_states=65536):
    """Walk the current branch and log arrivals, operations, and reconnections.

    template_order is a permutation of every node, interpreted as the priority
    of fixed arrival-side markers. It is NOT inferred to be the author's full
    edge-label template. Starts/restarts use the first unvisited marker.
    At an unresolved underpass, branch into switch/splice; a splice swaps
    successors, then continues from the changed successor of the current node.
    Node visitation and crossing decoration are distinct records.
    """
    diagram.validate()
    template=tuple(template_order)
    n=len(diagram.successor)
    if len(template)!=n or set(template)!=set(range(n)):
        raise ValueError('template_order must permute all graph nodes')
    if isinstance(max_states,bool) or not isinstance(max_states,Integral) or max_states<1:
        raise ValueError('max_states must be a positive integer')
    if 2**len(diagram.crossings)>max_states:
        raise StateBudgetExceeded('full binary bound exceeds max_states')
    owner={node:cid for cid,c in enumerate(diagram.crossings) for node in (c.first,c.second)}
    original=trace_components(diagram.successor)
    original_pairs=[(nodes[0],nodes[-1]) for nodes,closed in original if not closed]
    leaves=[]

    def walk(successor, cursor, visited, decorated, weight, events, operations):
        # Each linear stretch is iterative. Only underpasses create recursion.
        while True:
            if cursor is None or cursor in visited:
                cursor=next((node for node in template if node not in visited),None)
                if cursor is None:
                    components=trace_components(successor)
                    pairs=[(nodes[0],nodes[-1]) for nodes,closed in components if not closed]
                    cycles=endpoint_cycle_orbits(original_pairs,pairs)
                    closed_count=sum(closed for _,closed in components)
                    assert len(decorated)==len(diagram.crossings)
                    exponent=closed_count+len(cycles)-1
                    leaves.append(dict(operations=list(operations),events=events,
                        successor=list(successor),components=[dict(nodes=list(nodes),closed=closed) for nodes,closed in components],
                        endpoint_pairs=pairs,segment_cycles=cycles,closed_count=closed_count,
                        exponent=exponent,weight=str(sp.expand(weight)),
                        contribution=str(sp.expand(weight*delta**exponent))))
                    return
                events=events+[dict(kind='start_or_restart',node=cursor)]
            visited=visited|{cursor}
            cid=owner.get(cursor)
            if cid is None or cid in decorated:
                events=events+[dict(kind='walk' if cid is None else 'revisit_decorated',
                                   node=cursor,crossing=cid,next_node=successor[cursor])]
                cursor=successor[cursor]
                continue
            c=diagram.crossings[cid]
            decorated=decorated|{cid}
            common=dict(kind='first_crossing',node=cursor,crossing=cid,
                        first_over=cursor==c.over,sign=c.sign)
            if cursor==c.over:
                events=events+[dict(common,operation='circle',next_node=successor[cursor],factor='1')]
                operations=operations+[f'circle_{cid}']
                cursor=successor[cursor]
                continue
            switch_factor=a**(-2*c.sign)
            switch_event=dict(common,operation='switch',next_node=successor[cursor],factor=str(switch_factor))
            walk(successor,successor[cursor],visited,decorated,weight*switch_factor,
                 events+[switch_event],operations+[f'switch_{cid}'])
            changed=list(successor)
            before=[changed[c.first],changed[c.second]]
            changed[c.first],changed[c.second]=changed[c.second],changed[c.first]
            splice_factor=c.sign*a**(-c.sign)*z
            splice_event=dict(common,operation='splice',next_node=changed[cursor],
                              factor=str(splice_factor),swapped_nodes=[c.first,c.second],
                              outgoing_before=before,outgoing_after=[changed[c.first],changed[c.second]])
            walk(tuple(changed),changed[cursor],visited,decorated,weight*splice_factor,
                 events+[splice_event],operations+[f'splice_{cid}'])
            return

    walk(diagram.successor,None,set(),set(),sp.S.One,[],[])
    return TraversalAudit(sp.expand(sum(sp.sympify(leaf['contribution']) for leaf in leaves)),
                          tuple(leaves),template)


# Template
from dataclasses import dataclass

@dataclass(frozen=True)
class EdgeTemplate:
    original: Diagram
    expanded: Diagram
    legs: tuple
    arcs: tuple
    arc_order: tuple
    markers: tuple
    node_priority: tuple
    convention: str = 'all_original_legs_before_detached_circles'


def build_edge_template(diagram, *, leg_order, arc_order=None):
    """One persistent marker on each maximal arc between crossings/endpoints.

    Degree-two subdivision vertices introduce no new template labels.
    An uncrossed circle has one anchor and one marker. Markers lie on the
    original arc, keep their identities on smoothing, and are never relabeled.
    """
    diagram.validate()
    incoming={v for v in diagram.successor if v is not None}
    heads=set(range(len(diagram.successor)))-incoming
    legs=tuple(leg_order)
    if not heads or len(legs)!=len(heads) or set(legs)!=heads:
        raise ValueError('leg_order must permute every open head')
    crossing_nodes={n for c in diagram.crossings for n in (c.first,c.second)}
    core=set(heads)|{i for i,v in enumerate(diagram.successor) if v is None}|crossing_nodes
    components=trace_components(diagram.successor,legs)
    for nodes,closed in components:
        if closed and not core.intersection(nodes):core.add(nodes[0])
    arcs=[]
    for nodes,_ in components:
        for start in nodes:
            if start not in core or diagram.successor[start] is None:continue
            path=[start];cursor=diagram.successor[start]
            while True:
                path.append(cursor)
                if cursor in core:break
                cursor=diagram.successor[cursor]
                if cursor is None:raise ValueError('arc ended before a terminal core node')
            arcs.append(tuple(path))
    keys=tuple(path[0] for path in arcs)
    order=keys if arc_order is None else tuple(arc_order)
    if len(order)!=len(keys) or set(order)!=set(keys):
        raise ValueError('arc_order must permute the original directed arc origins')
    succ=list(diagram.successor);markers={}
    for path in arcs:
        start=path[0];marker=len(succ)
        succ.append(succ[start]);succ[start]=marker;markers[start]=marker
    expanded=Diagram(tuple(succ),diagram.crossings);expanded.validate()
    marker_priority=tuple(markers[key] for key in order)
    prefix=legs+marker_priority
    priority=prefix+tuple(i for i in range(len(succ)) if i not in prefix)
    return EdgeTemplate(diagram,expanded,legs,tuple(arcs),order,
                        tuple((key,markers[key]) for key in order),priority)


def trace_edge_template(template, *, max_states=65536):
    result=trace_sta_branches(template.expanded,template_order=template.node_priority,
                              max_states=max_states)
    markers={node for _,node in template.markers}
    legs=set(template.legs)
    # No hidden fallback to an unlabeled ordinary vertex/crossing is allowed.
    for leaf in result.leaves:
        components=trace_components(tuple(leaf['successor']))
        closed_nodes={node for nodes,closed in components if closed for node in nodes}
        for event in leaf['events']:
            if event['kind']=='start_or_restart':
                node=event['node']
                if node not in legs and (node not in markers or node not in closed_nodes):
                    raise ValueError('restart is neither an original leg nor a closed-component marker')
    return result


# Projection
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ProjectedDiagram:
    diagram: Diagram
    normal: tuple
    crossings: tuple
    edge_visit_order: tuple


def diagram_from_curves(curves,direction,*,closed=None,tolerance=1e-10):
    if not np.isfinite(tolerance) or not 0 < tolerance < .5:
        raise ValueError("tolerance must be finite and between zero and 0.5")
    curves=list(curves)
    v=unit_normal(direction)
    if closed is None:closed=[False]*len(curves)
    if not curves or len(closed)!=len(curves):raise ValueError('curves and closed flags must be nonempty and aligned')
    if any(type(flag) is not bool for flag in closed):raise ValueError("closed flags must be Boolean")
    points=[];successor=[];edges=[]
    for path,is_closed in zip(curves,closed):
        path=np.asarray(path,dtype=float)
        if path.ndim!=2 or path.shape[1]!=3 or len(path)<(3 if is_closed else 2) or not np.all(np.isfinite(path)):
            raise ValueError('invalid polygonal component')
        offset=len(points);points.extend(path);successor.extend([None]*len(path))
        for j in range(len(path) if is_closed else len(path)-1):
            u=offset+j;w=offset+(j+1)%len(path)
            if np.linalg.norm(np.asarray(points[w])-np.asarray(points[u]))==0:raise ValueError('zero-length edge')
            edges.append((u,w));successor[u]=w
    points=np.asarray(points)
    scale=max(np.linalg.norm(points.max(axis=0)-points.min(axis=0)),1e-30)
    projected=points-np.outer(points@v,v)
    projected_tangents=[]
    for u,w in edges:
        tangent=projected[w]-projected[u]
        if np.linalg.norm(tangent)<=tolerance*scale:raise DegenerateProjection('edge collapses in projection')
        projected_tangents.append(tangent)
    records=[];events={edge:[] for edge in edges};crossings=[]
    for i,(u,w) in enumerate(edges):
        for j in range(i+1,len(edges)):
            x,y=edges[j]
            shared={u,w}&{x,y}
            if shared:
                pivot=next(iter(shared))
                first=next(node for node in (u,w) if node!=pivot)
                second=next(node for node in (x,y) if node!=pivot)
                da=projected[first]-projected[pivot];db=projected[second]-projected[pivot]
                if np.linalg.norm(np.cross(da,db)) <= tolerance*np.linalg.norm(da)*np.linalg.norm(db) and np.dot(da,db)>0:
                    raise DegenerateProjection('adjacent projected segments overlap beyond their common vertex')
                continue
            ta,tb=projected_tangents[i],projected_tangents[j]
            la,lb=np.linalg.norm(ta),np.linalg.norm(tb)
            if np.linalg.norm(np.cross(ta,tb))<=tolerance*la*lb:
                separation=np.linalg.norm(np.cross(ta,projected[x]-projected[u]))/la
                if separation>tolerance*scale:continue
                interval=sorted([np.dot(projected[k]-projected[u],ta)/la**2 for k in (x,y)])
                if interval[1]<-tolerance or interval[0]>1+tolerance:continue
                raise DegenerateProjection('nonadjacent projected segments are collinear and overlap or touch')
            try:depth=crossing_depth(points[u],points[w],points[x],points[y],v,tolerance=tolerance)
            except NoInteriorCrossing:continue
            first=len(successor);second=first+1;successor.extend([None,None])
            over=first if depth.a_is_over else second
            tangent_a=points[w]-points[u];tangent_b=points[y]-points[x]
            tangent_over,tangent_under=(tangent_a,tangent_b) if depth.a_is_over else (tangent_b,tangent_a)
            determinant=float(np.dot(np.cross(tangent_over,tangent_under),v))
            # Matches the over/under arrows of submitted Figure 1 (L+).
            sign=1 if determinant>0 else -1
            cid=len(crossings);crossings.append(Crossing(first,second,over,sign))
            events[(u,w)].append((depth.parameter_a,first,cid))
            events[(x,y)].append((depth.parameter_b,second,cid))
            records.append({'id':cid,'edge_a':[u,w],'edge_b':[x,y],'t':depth.parameter_a,'s':depth.parameter_b,
                'depth':depth.depth_difference,'sign':sign,'a_is_over':depth.a_is_over})
    visit_order=[]
    for edge,visits in events.items():
        visits.sort()
        if any(abs(right[0]-left[0])<=tolerance for left,right in zip(visits,visits[1:])):
            raise DegenerateProjection('multiple crossings at the same projected location')
        path=[edge[0]]+[node for _,node,_ in visits]+[edge[1]]
        for u,w in zip(path,path[1:]):successor[u]=w
        visit_order.append({'edge':list(edge),'crossing_ids':[cid for _,_,cid in visits],'parameters':[t for t,_,_ in visits]})
    diagram=Diagram(tuple(successor),tuple(crossings));diagram.validate()
    return ProjectedDiagram(diagram,tuple(v),tuple(records),tuple(visit_order))


# Api
from dataclasses import dataclass,replace
from numbers import Integral
import numpy as np
import sympy as sp


def _permutation(values,expected,name):
    values=tuple(values);expected=tuple(expected)
    if any(isinstance(x,bool) or not isinstance(x,Integral) for x in values):
        raise ValueError(name+' must contain integer indices')
    values=tuple(map(int,values))
    if len(values)!=len(expected) or set(values)!=set(expected):
        raise ValueError(name+' must permute '+str(expected))
    return values


@dataclass(frozen=True)
class PolynomialResult:
    regular_polynomial: object
    polynomial: object
    original_writhe: int
    original_endpoint_pairs: tuple
    leg_order: tuple
    trace: object
    crossings: int
    template: object = None
    projection: object = None
    component_order: tuple = ()
    source_vertex_paths: tuple = ()
    scope: str = 'manuscript_formula_single_projection'

    @property
    def H(self):return self.regular_polynomial
    @property
    def P(self):return self.polynomial
    @property
    def open_components(self):return len(self.original_endpoint_pairs)

    def evaluate(self,alpha,z_value):
        av,zv=sp.sympify(alpha),sp.sympify(z_value)
        if any(v.is_number is not True or v.is_finite is not True or v.is_zero is not False for v in (av,zv)):
            raise ValueError('alpha and z must be finite nonzero numeric values')
        value=self.P.subs({a:av,z:zv})
        if value.is_finite is not True:raise ValueError('nonfinite polynomial evaluation')
        return value

    def to_dict(self):
        return dict(scope=self.scope,H=str(self.H),P=str(self.P),polynomial=str(self.P),
            original_writhe=self.original_writhe,normalization_factor=str(a**(-self.original_writhe)),
            original_endpoint_pairs=self.original_endpoint_pairs,open_components=self.open_components,
            leg_order=self.leg_order,component_order=self.component_order,
            source_vertex_paths=self.source_vertex_paths,crossings=self.crossings,
            normal=None if self.projection is None else self.projection.normal,
            arc_order=None if self.template is None else self.template.arc_order,
            markers=None if self.template is None else self.template.markers,
            node_priority=self.trace.template,leaves=self.trace.leaves)


def evaluate_diagram(diagram,*,leg_order=None,arc_order=None,max_states=65536):
    """Evaluate H=sum raw_weight*delta**(c+k-1), P=a**(-w)*H.

    Directed graph heads default to increasing vertex index; an explicit
    leg_order overrides this. Original open heads precede separated circles.
    For geometric input use projected_polynomial, which defaults to input
    component order. No mathematical-proof opt-in is required.
    """
    diagram.validate()
    incoming={node for node in diagram.successor if node is not None}
    heads=sorted(set(range(len(diagram.successor)))-incoming)
    legs=_permutation(heads if leg_order is None else leg_order,heads,'leg_order')
    if heads:
        template=build_edge_template(diagram,leg_order=legs,arc_order=arc_order)
        trace=trace_edge_template(template,max_states=max_states)
    else:
        if arc_order is not None:raise ValueError('arc_order applies to open-diagram templates')
        template=None
        trace=trace_sta_branches(diagram,template_order=range(len(diagram.successor)),max_states=max_states)
    components=trace_components(diagram.successor,legs)
    hl=tuple((nodes[0],nodes[-1]) for nodes,closed in components if not closed)
    writhe=sum(c.sign for c in diagram.crossings)
    total_h=sp.S.Zero
    for leaf in trace.leaves:
        raw=sp.S.One
        for operation in leaf['operations']:
            kind,cid=operation.split('_');sign=diagram.crossings[int(cid)].sign
            raw*=a**sign if kind=='circle' else a**(-sign) if kind=='switch' else sign*z
        raw=sp.expand(raw)
        terminal=delta**leaf['exponent']
        h_term=sp.expand(raw*terminal)
        p_term=sp.expand(a**(-writhe)*h_term)
        if sp.expand(p_term-sp.sympify(leaf['contribution']))!=0:
            raise ArithmeticError('raw and normalized state contributions disagree')
        leaf.update(original_endpoint_pairs=hl,current_endpoint_pairs=leaf['endpoint_pairs'],
            c=leaf['closed_count'],k=len(leaf['segment_cycles']),
            terminal_factor=str(terminal),raw_vertex_weight=str(raw),
            normalized_vertex_weight=leaf['weight'],H_contribution=str(h_term),P_contribution=str(p_term))
        total_h+=h_term
    total_h=sp.expand(total_h)
    polynomial=sp.expand(a**(-writhe)*total_h)
    if sp.expand(polynomial-trace.polynomial)!=0:raise ArithmeticError('global normalization mismatch')
    return PolynomialResult(total_h,polynomial,writhe,hl,legs,trace,len(diagram.crossings),template)


def projected_polynomial(curves,direction,*,closed=None,component_order=None,arc_order=None,
                         max_states=65536,tolerance=1e-10):
    """Compute one projection of one or more oriented polygonal curves.

    Point order fixes orientation. component_order contains indices of OPEN
    input components; default is their input order. Closed components are
    reached subsequently using fixed arc markers. All actual orders are
    returned. The direction is reused for projection, depth, and signs.
    """
    curves=list(curves);flags=[False]*len(curves) if closed is None else list(closed)
    built=diagram_from_curves(curves,direction,closed=flags,tolerance=tolerance)
    open_indices=[i for i,flag in enumerate(flags) if not flag]
    order=_permutation(open_indices if component_order is None else component_order,open_indices,'component_order')
    offsets=[];offset=0
    for curve in curves:offsets.append(offset);offset+=len(curve)
    try:
        result=evaluate_diagram(built.diagram,leg_order=[offsets[i] for i in order],
            arc_order=arc_order,max_states=max_states)
    except StateBudgetExceeded as exc:
        exc.crossings=len(built.diagram.crossings)
        exc.writhe=sum(c.sign for c in built.diagram.crossings)
        raise
    return replace(result,projection=built,component_order=order)


def curves_from_coordinates(coords,neighbours):
    """Validate directed neighbours and return curves, closed flags, source paths."""
    points=np.asarray(coords,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('coords must be a finite N by 3 array with at least two points')
    if len(neighbours)!=len(points):raise ValueError('neighbours must align with coords')
    rows=[]
    for i,pair in enumerate(neighbours):
        if len(pair)!=2 or any(isinstance(x,bool) or not isinstance(x,Integral) or x < -1 or x>=len(points) for x in pair):
            raise ValueError('invalid predecessor/successor indices')
        pair=tuple(map(int,pair))
        if i in pair or pair==(-1,-1) or pair[0]==pair[1]:raise ValueError('isolated or degenerate component')
        rows.append(pair)
    for i,(prev,nxt) in enumerate(rows):
        if prev!=-1 and rows[prev][1]!=i:raise ValueError('nonreciprocal predecessor')
        if nxt!=-1 and rows[nxt][0]!=i:raise ValueError('nonreciprocal successor')
    parts=trace_components(tuple(None if nxt==-1 else nxt for _,nxt in rows))
    paths=tuple(nodes for nodes,_ in parts)
    return [points[list(nodes)] for nodes,_ in parts],[flag for _,flag in parts],paths


def polynomial_from_coordinates(coords,neighbours,direction,*,component_order=None,
                                max_states=65536,tolerance=1e-10):
    """Fixed projection of the existing directed coordinate/neighbour format."""
    curves,flags,paths=curves_from_coordinates(coords,neighbours)
    result=projected_polynomial(curves,direction,closed=flags,component_order=component_order,
        max_states=max_states,tolerance=tolerance)
    return replace(result,source_vertex_paths=paths)


# Normalization
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class NormalizedGeometry:
    points: list
    neighbours: list
    report: dict

    def to_dict(self):
        return dict(points=self.points,neighbours=self.neighbours,normalization=self.report)


def normalize_adjacent_duplicates(coords,neighbours):
    """Contract exact adjacent duplicates, preserving directed components.

    The old-to-new map includes EVERY input vertex. A component reduced to
    fewer than two open / three closed vertices raises ValueError; no component
    is silently removed. Unchanged input keeps its original vertex numbering.
    Closed components can merge equal vertices across the closing edge.
    """
    points=np.asarray(coords,dtype=float)
    _,flags,paths=curves_from_coordinates(points,neighbours)
    all_groups=[];components=[]
    for path,closed in zip(paths,flags):
        groups=[]
        for vertex in path:
            if groups and np.array_equal(points[groups[-1][-1]],points[vertex]):
                groups[-1].append(vertex)
            else:groups.append([vertex])
        if closed and len(groups)>1 and np.array_equal(points[groups[-1][-1]],points[groups[0][0]]):
            groups[0].extend(groups.pop())
        minimum=3 if closed else 2
        if len(groups)<minimum:
            raise ValueError(f'component {len(components)} collapses to {len(groups)} distinct consecutive vertices; no component removed')
        components.append(dict(closed=closed,source_path=list(path),groups=groups))
        all_groups.extend(groups)
    # Preserve original numbering whenever no contraction is needed, and keep
    # each original open head as its representative, preserving head order.
    representatives=sorted(group[0] for group in all_groups)
    index={old:new for new,old in enumerate(representatives)}
    mapping=[None]*len(points)
    for group in all_groups:
        for old in group:mapping[old]=index[group[0]]
    rows=[[-1,-1] for _ in representatives]
    for component in components:
        path=[index[group[0]] for group in component['groups']]
        component['result_path']=path
        for i,node in enumerate(path):
            rows[node]=[path[i-1] if i or component['closed'] else -1,
                        path[(i+1)%len(path)] if i+1<len(path) or component['closed'] else -1]
    result=points[representatives].tolist()
    curves_from_coordinates(result,rows)  # Verify reciprocal rebuilt adjacency.
    report=dict(policy='exact_adjacent_coordinate_equality',changed=len(result)!=len(points),
        input_vertices=len(points),output_vertices=len(result),removed_vertices=len(points)-len(result),
        input_components=len(paths),output_components=len(components),old_to_new=mapping,
        retained_source_vertices=representatives,
        merged_groups=[group for group in all_groups if len(group)>1],components=components)
    return NormalizedGeometry(result,rows,report)


# Local curves
from numbers import Integral
import numpy as np
from scipy.spatial import cKDTree


def extract_local_geometry(coords,center,inner,outer):
    points=np.asarray(coords,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('coords must be finite N by 3, N >= 2')
    if isinstance(center,bool) or not isinstance(center,Integral) or not 0<=center<len(points):
        raise ValueError('invalid center index')
    if not np.isfinite([inner,outer]).all() or not 0<=inner<outer:
        raise ValueError('require finite 0 <= inner < outer')
    candidates=sorted(set(cKDTree(points).query_ball_point(points[center],r=outer))|{int(center)})
    indices=np.array(candidates,dtype=int)
    distance=np.linalg.norm(points[indices]-points[center],axis=1)
    selected=indices[((distance>=inner)&(distance<outer))|(indices==center)].tolist()
    runs=[]
    for i in selected:
        if runs and i==runs[-1][-1]+1:runs[-1].append(i)
        else:runs.append([i])
    vertices=[];rows=[];provenance=[]
    for run in runs:
        local=[];origin=[]
        if run[0]>0:
            local.append((points[run[0]-1]+points[run[0]])*.5)
            origin.append(dict(kind='midpoint',source_indices=[run[0]-1,run[0]]))
        local.extend(points[run]);origin.extend(dict(kind='CA',source_indices=[i]) for i in run)
        if run[-1]<len(points)-1:
            local.append((points[run[-1]]+points[run[-1]+1])*.5)
            origin.append(dict(kind='midpoint',source_indices=[run[-1],run[-1]+1]))
        if len(local)<2:raise ValueError('local component has no nonzero curve extent')
        offset=len(vertices);vertices.extend(local);provenance.extend(origin)
        rows.extend([[offset+i-1 if i else -1,offset+i+1 if i+1<len(local) else -1] for i in range(len(local))])
    normalized=normalize_adjacent_duplicates(vertices,rows)
    report=dict(normalized.report,extraction=dict(center=int(center),inner=float(inner),outer=float(outer),
        selected_indices=selected,runs=runs,pre_normalization_vertex_provenance=provenance,
        shell_rule='inner <= CA-center distance < outer; center always retained; no tolerance expansion',
        boundary_rule='Retain terminal CA once; append midpoint only if adjacent original CA exists',
        connectivity_rule='Consecutive global input indices, unchanged from legacy extraction'))
    return NormalizedGeometry(normalized.points,normalized.neighbours,report)


# Average
from dataclasses import dataclass,asdict,replace
from numbers import Integral
from pathlib import Path
import hashlib,json,math,platform
import numpy as np
import sympy as sp


class IncompleteProjectionAverage(RuntimeError):
    pass


@dataclass(frozen=True)
class ProjectionAttempt:
    index: int
    direction: tuple
    normal: tuple
    status: str
    crossings: object = None
    writhe: object = None
    H: object = None
    P: object = None
    leaf_count: object = None
    detail: str = ''
    state_details: object = None


@dataclass(frozen=True)
class ProjectionAverage:
    status: str
    H: object
    P: object
    requested_valid: int
    attempts: tuple
    planned_directions: tuple
    metadata: dict
    reason: str = ''

    @property
    def accepted(self):return sum(x.status=='accepted' for x in self.attempts)
    @property
    def degeneracies(self):return sum(x.status=='degenerate' for x in self.attempts)
    @property
    def crossing_free(self):return sum(x.status=='accepted' and x.crossings==0 for x in self.attempts)
    @property
    def polynomial(self):
        self.require_complete();return self.P

    def require_complete(self):
        if self.status!='complete':raise IncompleteProjectionAverage(self.reason or self.status)
        return self

    def evaluate(self,alpha,z_value):
        self.require_complete()
        av,zv=sp.sympify(alpha),sp.sympify(z_value)
        if any(v.is_number is not True or v.is_finite is not True or v.is_zero is not False for v in (av,zv)):
            raise ValueError('alpha and z must be finite nonzero numeric values')
        value=self.P.subs({a:av,z:zv})
        if value.is_finite is not True:raise ValueError('nonfinite mean polynomial evaluation')
        return value

    def to_dict(self):
        return dict(status=self.status,H=None if self.H is None else str(self.H),
            P=None if self.P is None else str(self.P),reason=self.reason,
            requested_valid=self.requested_valid,attempted=len(self.attempts),accepted=self.accepted,
            degeneracies=self.degeneracies,accepted_crossing_free=self.crossing_free,
            planned_directions=self.planned_directions,metadata=self.metadata,
            attempts=[asdict(x) for x in self.attempts])


def _integer(value,name):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<1:
        raise ValueError(name+' must be a positive integer')
    return int(value)


def _prepare(curves,closed,component_order,max_states,tolerance,include_states):
    curves=list(curves);flags=[False]*len(curves) if closed is None else list(closed)
    if not curves or len(flags)!=len(curves) or any(type(flag) is not bool for flag in flags):
        raise ValueError('nonempty curves and Boolean closed flags must align')
    if not math.isfinite(tolerance) or not 0<tolerance<.5:raise ValueError('invalid tolerance')
    _integer(max_states,'max_states')
    if type(include_states) is not bool:raise ValueError('include_states must be Boolean')
    arrays=[]
    for curve,flag in zip(curves,flags):
        p=np.array(curve,dtype=float,copy=True)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<(3 if flag else 2) or not np.isfinite(p).all():
            raise ValueError('invalid polygonal component')
        edges=np.diff(np.vstack([p,p[:1]]) if flag else p,axis=0)
        if np.any(np.linalg.norm(edges,axis=1)==0):raise ValueError('zero-length edge')
        arrays.append(p)
    opened=[i for i,flag in enumerate(flags) if not flag]
    order=_permutation(opened if component_order is None else component_order,opened,'component_order')
    return arrays,flags,order


def _metadata(arrays,flags,order,directions,source,seed,tolerance,max_states,include_states):
    encoded=json.dumps(dict(curves=[p.tolist() for p in arrays],closed=flags,component_order=order),
        sort_keys=True,allow_nan=False).encode()
    source_file=Path(__file__).resolve()
    return dict(sampling=source,seed=seed,rng='numpy.PCG64' if seed is not None else None,
        numpy_version=np.__version__,sympy_version=sp.__version__,python_version=platform.python_version(),
        input_sha256=hashlib.sha256(encoded).hexdigest(),
        direction_plan_sha256=hashlib.sha256(np.asarray(directions,dtype='<f8').tobytes()).hexdigest(),
        code_sha256={source_file.name:hashlib.sha256(source_file.read_bytes()).hexdigest()},
        closed=flags,component_order=order,tolerance=tolerance,max_states=int(max_states),include_states=include_states,
        planned_attempts=len(directions),normalization='mean of per-direction a^(-w)*H; no normalization of mean H',
        rejection_policy='only geometric degeneracy may consume a bounded replacement; other failures invalidate mean',
        scope='numerical average of manuscript formula; sample size sufficiency not inferred from completion')


def _symbolic(value):
    value=sp.sympify(value)
    if not isinstance(value,sp.Expr) or value.free_symbols-{a,z} or value.has(sp.nan,sp.oo,-sp.oo,sp.zoo):
        raise ValueError('invalid polynomial returned by single-projection evaluator')
    return value


def _run(arrays,flags,order,directions,count,metadata):
    plan=tuple(tuple(float(x) for x in v) for v in directions)
    attempts=[];h_values=[];p_values=[]
    def incomplete(reason):
        return ProjectionAverage('incomplete',None,None,count,tuple(attempts),plan,metadata,reason)
    for index,raw in enumerate(plan,1):
        normal=tuple(map(float,unit_normal(raw)))
        try:
            result=projected_polynomial(arrays,raw,closed=flags,component_order=order,
                tolerance=metadata['tolerance'],max_states=metadata['max_states'])
            hp,pp=_symbolic(result.H),_symbolic(result.P)
        except DegenerateProjection as exc:
            attempts.append(ProjectionAttempt(index,raw,normal,'degenerate',detail=str(exc)));continue
        except StateBudgetExceeded as exc:
            attempts.append(ProjectionAttempt(index,raw,normal,'resource_limit',getattr(exc,'crossings',None),getattr(exc,'writhe',None),detail=str(exc)))
            return incomplete('resource_limit')
        except Exception as exc:
            attempts.append(ProjectionAttempt(index,raw,normal,'evaluation_error',detail=f'{type(exc).__name__}: {exc}'))
            return incomplete('evaluation_error')
        attempts.append(ProjectionAttempt(index,raw,normal,'accepted',result.crossings,result.original_writhe,
            str(hp),str(pp),len(result.trace.leaves),state_details=result.to_dict() if metadata['include_states'] else None))
        h_values.append(hp);p_values.append(pp)
        if len(p_values)==count:
            try:
                mean_h=_symbolic(sp.expand(sp.Add(*h_values)/sp.Integer(count)))
                mean_p=_symbolic(sp.expand(sp.Add(*p_values)/sp.Integer(count)))
            except Exception as exc:return incomplete(f'aggregation_error: {type(exc).__name__}: {exc}')
            return ProjectionAverage('complete',mean_h,mean_p,count,tuple(attempts),plan,metadata)
    return incomplete('attempt_budget_exhausted')


def average_random_projections(curves,count,*,seed,max_attempts=None,closed=None,component_order=None,
                               max_states=65536,tolerance=1e-10,include_states=False):
    """Equal-weight Monte Carlo using spherical-area-uniform directions.

    count is the target number of successful projections, including zero
    crossings and true zero polynomials. By default exactly count attempts
    are budgeted; explicit max_attempts may allow replacing degeneracies.
    """
    count=_integer(count,'count');limit=_integer(count if max_attempts is None else max_attempts,'max_attempts')
    if limit<count:raise ValueError('max_attempts must be at least count')
    if isinstance(seed,bool) or not isinstance(seed,Integral) or seed<0:raise ValueError('seed must be a nonnegative integer')
    arrays,flags,order=_prepare(curves,closed,component_order,max_states,tolerance,include_states)
    directions=sample_sphere_directions(limit,seed=int(seed))
    metadata=_metadata(arrays,flags,order,directions,'normalized_gaussian_uniform_sphere_area',int(seed),
        tolerance,max_states,include_states)
    return _run(arrays,flags,order,directions,count,metadata)


def average_fixed_directions(curves,directions,*,required_valid=None,closed=None,component_order=None,
                             max_states=65536,tolerance=1e-10,include_states=False):
    """Equal-weight mean over a supplied direction plan; no uniformity assumed.

    Default target is the whole plan. To replace degenerate directions from
    within a longer plan, explicitly request a smaller required_valid count.
    Preserves supplied vectors for exact replay of the input direction plan.
    """
    directions=np.asarray(directions,dtype=float)
    if directions.ndim!=2 or directions.shape[1]!=3 or len(directions)==0:raise ValueError('directions must be N by 3')
    for direction in directions:unit_normal(direction)
    count=_integer(len(directions) if required_valid is None else required_valid,'required_valid')
    if count>len(directions):raise ValueError('required_valid exceeds direction plan')
    arrays,flags,order=_prepare(curves,closed,component_order,max_states,tolerance,include_states)
    metadata=_metadata(arrays,flags,order,directions,'explicit_directions_equal_weights',None,
        tolerance,max_states,include_states)
    return _run(arrays,flags,order,directions,count,metadata)


def average_random_from_coordinates(coords,neighbours,count,*,seed,**kwargs):
    curves,flags,paths=curves_from_coordinates(coords,neighbours)
    result=average_random_projections(curves,count,seed=seed,closed=flags,**kwargs)
    return replace(result,metadata=dict(result.metadata,source_vertex_paths=paths))


def average_fixed_from_coordinates(coords,neighbours,directions,**kwargs):
    curves,flags,paths=curves_from_coordinates(coords,neighbours)
    result=average_fixed_directions(curves,directions,closed=flags,**kwargs)
    return replace(result,metadata=dict(result.metadata,source_vertex_paths=paths))

# Conventional alias for the algebraic variable.
alpha = a
