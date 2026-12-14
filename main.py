"""Exact minimum vertex cover for a batch of small undirected graphs.

Reads the single batch file in /input and writes one answer per graph to
/output/<id>.out.  A minimum vertex cover is the complement of a maximum
independent set, so each graph is solved as a maximum independent set
problem over 40-bit vertex masks:

* isolated vertices never belong to a cover and are dropped up front;
* the graph is split into connected components, solved separately;
* a bipartite component is settled by Koenig's theorem: its minimum
  cover equals a maximum matching, found with augmenting paths;
* any other component is a maximum independent set problem, i.e. a
  maximum clique in the complement graph, solved with a Tomita-style
  branch and bound whose greedy colouring bounds each branch.  Small
  components use a memoised take-it-or-leave-it branch on a
  highest-degree vertex with degree-0/1 reductions instead, which is
  faster there.  Everything runs on integer vertex masks.
"""

import os


def mis_branch(adj, verts):
    """Maximum independent set size in `verts`, by memoised branching."""
    memo = {}

    def solve(p):
        # Reduction loop: peel isolated vertices and leaves.
        taken = 0
        while p:
            # Find a vertex of degree <= 1 within p, if one exists.
            leaf = -1
            leaf_nb = 0
            q = p
            while q:
                low = q & -q
                v = low.bit_length() - 1
                nb = adj[v] & p
                if not nb:
                    taken += 1
                    p ^= low
                    leaf = -2
                    break
                if nb & (nb - 1) == 0:
                    leaf = v
                    leaf_nb = nb
                    break
                q ^= low
            if leaf == -2:
                continue
            if leaf >= 0:
                # Take the leaf, drop it and its only neighbour.
                taken += 1
                p &= ~(1 << leaf)
                p &= ~leaf_nb
                continue
            break
        if not p:
            return taken
        hit = memo.get(p)
        if hit is not None:
            return taken + hit
        # Branch on a highest-degree vertex.
        best_v = -1
        best_deg = -1
        best_nb = 0
        q = p
        while q:
            low = q & -q
            v = low.bit_length() - 1
            nb = adj[v] & p
            deg = nb.bit_count()
            if deg > best_deg:
                best_deg = deg
                best_v = v
                best_nb = nb
            q ^= low
        with_v = 1 + solve(p & ~best_nb & ~(1 << best_v))
        without_v = solve(p & ~(1 << best_v))
        result = with_v if with_v >= without_v else without_v
        memo[p] = result
        return taken + result

    return solve(verts)


def mis_tomita(adj, verts):
    """Maximum independent set size in `verts`: max clique of complement."""
    vs = []
    q = verts
    while q:
        low = q & -q
        vs.append(low.bit_length() - 1)
        q ^= low
    n = len(vs)
    # Complement adjacency, relabelled 0..n-1.
    comp = [0] * n
    for i, v in enumerate(vs):
        mask = 0
        row = adj[v]
        for j, u in enumerate(vs):
            if i != j and not (row >> u) & 1:
                mask |= 1 << j
        comp[i] = mask
    best = 0

    def expand(depth, p):
        nonlocal best
        # Greedy colouring: order[i] got colour colours[i], nondecreasing.
        order = []
        colours = []
        rest = p
        colour = 0
        while rest:
            colour += 1
            avail = rest
            while avail:
                low = avail & -avail
                v = low.bit_length() - 1
                order.append(v)
                colours.append(colour)
                rest &= ~low
                avail &= ~low
                avail &= ~comp[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = order[i]
            nxt = p & comp[v]
            if nxt:
                expand(depth + 1, nxt)
            elif depth + 1 > best:
                best = depth + 1
            p &= ~(1 << v)

    if n:
        expand(0, (1 << n) - 1)
    return best


def bipartite_cover(adj, comp):
    """Minimum cover of a bipartite component, or None if not bipartite."""
    colour = {}
    seed = (comp & -comp).bit_length() - 1
    colour[seed] = 0
    stack = [seed]
    left = []
    while stack:
        v = stack.pop()
        if colour[v] == 0:
            left.append(v)
        nb = adj[v] & comp
        while nb:
            low = nb & -nb
            u = low.bit_length() - 1
            nb ^= low
            if u in colour:
                if colour[u] == colour[v]:
                    return None
            else:
                colour[u] = colour[v] ^ 1
                stack.append(u)
    # Maximum matching by augmenting paths (Koenig: its size is the cover).
    match_r = {}

    def augment(v, seen):
        nb = adj[v] & comp
        while nb:
            low = nb & -nb
            u = low.bit_length() - 1
            nb ^= low
            if u in seen:
                continue
            seen.add(u)
            if u not in match_r or augment(match_r[u], seen):
                match_r[u] = v
                return True
        return False

    matched = 0
    for v in left:
        if augment(v, set()):
            matched += 1
    return matched


def cover_size(n, adj):
    """Minimum vertex cover size of one graph given as adjacency masks."""
    verts = 0
    for v in range(n):
        if adj[v]:
            verts |= 1 << v
    cover = 0
    while verts:
        # Peel off one connected component.
        seed = verts & -verts
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            q = frontier
            while q:
                low = q & -q
                nxt |= adj[low.bit_length() - 1]
                q ^= low
            frontier = nxt & verts & ~comp
            comp |= frontier
        verts &= ~comp
        bip = bipartite_cover(adj, comp)
        if bip is not None:
            cover += bip
        elif comp.bit_count() <= 22:
            cover += comp.bit_count() - mis_branch(adj, comp)
        else:
            cover += comp.bit_count() - mis_tomita(adj, comp)
    return cover


def main():
    names = sorted(os.listdir("/input"))
    name = names[0]
    with open(os.path.join("/input", name), "rb") as fh:
        data = list(map(int, fh.read().split()))
    pos = 0
    t = data[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = data[pos]
        m = data[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = data[pos]
            v = data[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(cover_size(n, adj)))
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", stem + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
