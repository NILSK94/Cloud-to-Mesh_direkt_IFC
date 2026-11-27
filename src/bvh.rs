//! BVH over triangles for fast point-to-mesh distance queries (f32, local frame).

type P = [f32; 3];

#[inline]
fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot(a: P, b: P) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn madd(a: P, b: P, s: f32) -> P {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

#[derive(Clone, Copy)]
struct Node {
    min: P,
    max: P,
    /// leaf: start index into tri order; inner: index of left child (right = left+1)
    a: u32,
    /// leaf: count (>0); inner: 0
    n: u32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    tris: Vec<[P; 3]>,
    normals: Vec<P>,
}

impl Bvh {
    pub fn build(tris_in: Vec<[P; 3]>) -> Bvh {
        let n = tris_in.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let cent: Vec<P> = tris_in
            .iter()
            .map(|t| [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0, (t[0][2] + t[1][2] + t[2][2]) / 3.0])
            .collect();
        let mut nodes = Vec::with_capacity(2 * n / 2 + 1);
        nodes.push(Node { min: [0.0; 3], max: [0.0; 3], a: 0, n: 0 });
        let mut stack = vec![(0usize, 0usize, n)];
        while let Some((ni, s, e)) = stack.pop() {
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            let mut cmn = [f32::INFINITY; 3];
            let mut cmx = [f32::NEG_INFINITY; 3];
            for &i in &order[s..e] {
                for v in &tris_in[i as usize] {
                    for k in 0..3 {
                        mn[k] = mn[k].min(v[k]);
                        mx[k] = mx[k].max(v[k]);
                    }
                }
                let c = cent[i as usize];
                for k in 0..3 {
                    cmn[k] = cmn[k].min(c[k]);
                    cmx[k] = cmx[k].max(c[k]);
                }
            }
            nodes[ni].min = mn;
            nodes[ni].max = mx;
            let count = e - s;
            if count <= 4 {
                nodes[ni].a = s as u32;
                nodes[ni].n = count as u32;
                continue;
            }
            let ext = sub(cmx, cmn);
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 } else if ext[1] >= ext[2] { 1 } else { 2 };
            let mid = s + count / 2;
            order[s..e].select_nth_unstable_by(mid - s, |&a, &b| cent[a as usize][axis].total_cmp(&cent[b as usize][axis]));
            let l = nodes.len();
            nodes.push(Node { min: [0.0; 3], max: [0.0; 3], a: 0, n: 0 });
            nodes.push(Node { min: [0.0; 3], max: [0.0; 3], a: 0, n: 0 });
            nodes[ni].a = l as u32;
            nodes[ni].n = 0;
            stack.push((l, s, mid));
            stack.push((l + 1, mid, e));
        }
        let tris: Vec<[P; 3]> = order.iter().map(|&i| tris_in[i as usize]).collect();
        let normals = tris
            .iter()
            .map(|t| {
                let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                let l = dot(n, n).sqrt();
                if l > 0.0 { [n[0] / l, n[1] / l, n[2] / l] } else { [0.0; 3] }
            })
            .collect();
        Bvh { nodes, tris, normals }
    }

    #[inline]
    fn box_d2(n: &Node, p: P) -> f32 {
        let mut d = 0.0;
        for k in 0..3 {
            let v = if p[k] < n.min[k] { n.min[k] - p[k] } else if p[k] > n.max[k] { p[k] - n.max[k] } else { 0.0 };
            d += v * v;
        }
        d
    }

    /// Returns (unsigned distance, sign (+1/-1) relative to the closest triangle's normal).
    pub fn nearest(&self, p: P) -> (f32, f32) {
        if self.tris.is_empty() {
            return (f32::INFINITY, 1.0);
        }
        let mut best = f32::INFINITY;
        let mut best_sign = 1.0f32;
        let mut stack: [u32; 128] = [0; 128];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if Self::box_d2(node, p) >= best {
                continue;
            }
            if node.n > 0 {
                for i in node.a..node.a + node.n {
                    let t = &self.tris[i as usize];
                    let c = closest_pt_tri(p, t[0], t[1], t[2]);
                    let d = sub(p, c);
                    let d2 = dot(d, d);
                    if d2 < best {
                        best = d2;
                        best_sign = if dot(d, self.normals[i as usize]) >= 0.0 { 1.0 } else { -1.0 };
                    }
                }
            } else {
                let l = node.a as usize;
                let dl = Self::box_d2(&self.nodes[l], p);
                let dr = Self::box_d2(&self.nodes[l + 1], p);
                if sp + 2 > stack.len() {
                    continue;
                }
                // push farther first so nearer is processed first
                if dl < dr {
                    stack[sp] = (l + 1) as u32;
                    stack[sp + 1] = l as u32;
                } else {
                    stack[sp] = l as u32;
                    stack[sp + 1] = (l + 1) as u32;
                }
                sp += 2;
            }
        }
        (best.sqrt(), best_sign)
    }
}

/// Christer Ericson, Real-Time Collision Detection, 5.1.5
#[inline]
fn closest_pt_tri(p: P, a: P, b: P, c: P) -> P {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return madd(a, ab, v);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return madd(a, ac, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return madd(b, sub(c, b), w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    madd(madd(a, ab, v), ac, w)
}
