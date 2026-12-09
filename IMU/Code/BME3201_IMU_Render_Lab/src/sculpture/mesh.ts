import * as THREE from 'three';
import { toThreeQuaternion, toThreeVector, type Vec3 } from '../pose/poseMath.ts';
import { boneIds, nativeToDomain, rigDefinition, skinWeights } from './rig.ts';
import type { Orientations, Side } from '../pose/PoseSource.ts';

/** Original binary layout; validate lengths before creating typed views. */
export function decodeSculpture(buffer: ArrayBuffer) {
  if (buffer.byteLength < 8) throw new Error('Sculpture header is incomplete');
  const h = new DataView(buffer), count = h.getUint32(0, true), indexCount = h.getUint32(4, true);
  if (!count || !indexCount || indexCount % 3 || 8 + count * 29 + indexCount * 4 !== buffer.byteLength) {
    throw new Error('Invalid sculpture binary');
  }
  let offset = 8;
  const positions = new Float32Array(buffer.slice(offset, offset += count * 12));
  const packedNormals = new Int16Array(buffer.slice(offset, offset += count * 6));
  const uvs = new Float32Array(buffer.slice(offset, offset += count * 8));
  const colors = new Uint8Array(buffer.slice(offset, offset += count * 3));
  const indices = new Uint32Array(buffer.slice(offset));
  if (positions.some((x) => !Number.isFinite(x)) || indices.some((i) => i >= count)) throw new Error('Invalid sculpture geometry');
  return { count, positions, packedNormals, uvs, colors, indices };
}

/** Source's deterministic alabaster texture (no remote image/environment assets). */
function alabaster() {
  const size = 256;
  const make = () => { const c = document.createElement('canvas'); c.width = size; c.height = size; return c; };
  const bump = make(), rough = make();
  const b = bump.getContext('2d')!, r = rough.getContext('2d')!;
  const bi = b.createImageData(size, size), ri = r.createImageData(size, size);
  const hash = (x: number, y: number, seed: number) => {
    const value = Math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453123;
    return value - Math.floor(value);
  };
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const nx = x / size, ny = y / size;
    const fine = hash(x, y, 1) * .55 + hash(x >> 1, y >> 1, 2) * .45;
    const vein = .5 + .5 * Math.sin((nx * 2 + Math.sin(ny * Math.PI * 2) * .18 + Math.cos(nx * Math.PI * 4) * .08) * Math.PI * 2);
    const bv = Math.round(122 + (fine - .5) * 18 + (vein - .5) * 8);
    const rv = Math.round(174 + (fine - .5) * 18 + (vein - .5) * 14);
    for (let k = 0; k < 3; k++) { bi.data[(y * size + x) * 4 + k] = bv; ri.data[(y * size + x) * 4 + k] = rv; }
    bi.data[(y * size + x) * 4 + 3] = ri.data[(y * size + x) * 4 + 3] = 255;
  }
  b.putImageData(bi, 0, 0); r.putImageData(ri, 0, 0);
  return [bump, rough].map((canvas) => {
    const texture = new THREE.CanvasTexture(canvas);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(3.5, 3.5); texture.anisotropy = 4;
    return texture;
  });
}

export function buildSculpture(buffer: ArrayBuffer, side: Side, textures = true) {
  const data = decodeSculpture(buffer), rig = rigDefinition(side);
  const positions = new Float32Array(data.positions.length), normals = new Float32Array(data.positions.length);
  const colors = new Float32Array(data.colors.length), weights = new Float32Array(data.count * 4);
  const skinIndex = new Uint16Array(data.count * 4), color = new THREE.Color();
  for (let i = 0; i < data.count; i++) {
    const p = Array.from(data.positions.slice(i * 3, i * 3 + 3)) as Vec3;
    positions.set(toThreeVector(nativeToDomain(p, side)), i * 3);
    const [nx, ny, nz] = Array.from(data.packedNormals.slice(i * 3, i * 3 + 3)).map((x) => x / 32767);
    normals.set(toThreeVector([nz, (side === 'left' ? -1 : 1) * nx, ny]), i * 3);
    const w = skinWeights(p);
    weights.set([...w, 0], i * 4); skinIndex.set([0, 1, 2, 0], i * 4);
    color.setRGB(data.colors[i * 3] / 255, data.colors[i * 3 + 1] / 255, data.colors[i * 3 + 2] / 255, THREE.SRGBColorSpace);
    colors.set([color.r, color.g, color.b], i * 3);
  }
  // Material groups only: one continuous skinned surface, never cut the joints.
  const buckets: number[][] = [[], [], []];
  for (let i = 0; i < data.indices.length; i += 3) {
    const tri = Array.from(data.indices.slice(i, i + 3));
    const sums = [0, 1, 2].map((j) => tri.reduce((sum, index) => sum + weights[index * 4 + j], 0));
    if (side === 'left') [tri[1], tri[2]] = [tri[2], tri[1]];
    buckets[sums.indexOf(Math.max(...sums))].push(...tri);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(data.uvs, 2));
  geometry.setAttribute('skinWeight', new THREE.BufferAttribute(weights, 4));
  geometry.setAttribute('skinIndex', new THREE.BufferAttribute(skinIndex, 4));
  geometry.setIndex(buckets.flat());
  let start = 0;
  buckets.forEach((indices, i) => { geometry.addGroup(start, indices.length, i); start += indices.length; });
  const [bumpMap, roughnessMap] = textures ? alabaster() : [];
  const materials = boneIds.map(() => new THREE.MeshPhysicalMaterial({
    color: 0xffffff, vertexColors: true, roughness: .72, roughnessMap: roughnessMap ?? null, bumpMap: bumpMap ?? null,
    bumpScale: .008 * .18, metalness: 0, sheen: .24, sheenRoughness: .68,
    sheenColor: new THREE.Color(0xf0f4fb), clearcoat: .05, clearcoatRoughness: .65, envMapIntensity: .42,
  }));
  const bones = boneIds.map((id) => { const bone = new THREE.Bone(); bone.name = id; return bone; });
  const toQ = (id: typeof boneIds[number]) => new THREE.Quaternion(...toThreeQuaternion(rig.bind[id]));
  bones[0].add(bones[1]); bones[1].add(bones[2]);
  bones[1].position.set(...toThreeVector(rig.shoulder));
  bones[1].quaternion.copy(toQ('upperArm'));
  bones[2].position.copy(new THREE.Vector3(...toThreeVector(rig.elbow))
    .sub(new THREE.Vector3(...toThreeVector(rig.shoulder))).applyQuaternion(toQ('upperArm').invert()));
  bones[2].quaternion.copy(toQ('upperArm').invert().multiply(toQ('forearm')));
  const mesh = new THREE.SkinnedMesh(geometry, materials);
  mesh.name = 'Motion Lab sculpture'; mesh.add(bones[0]); mesh.updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton(bones); mesh.bind(skeleton);
  mesh.castShadow = true; mesh.receiveShadow = true;
  mesh.frustumCulled = false; // bind bounds do not contain every calibrated arm pose
  return {
    mesh, bones, materials, geometry,
    update(pose: Orientations, stale: Record<typeof boneIds[number], boolean>) {
      for (let i = 0; i < boneIds.length; i++) {
        const id = boneIds[i], q = pose[id];
        if (q) {
          const world = new THREE.Quaternion(...toThreeQuaternion(q));
          const parentQ = i ? pose[boneIds[i - 1]] : undefined;
          bones[i].quaternion.copy(parentQ
            ? new THREE.Quaternion(...toThreeQuaternion(parentQ)).invert().multiply(world) : world);
        }
        const material = materials[i];
        material.color.set(stale[id] ? '#84909b' : '#ffffff');
        if (material.transparent !== stale[id]) { material.transparent = stale[id]; material.needsUpdate = true; }
        material.opacity = stale[id] ? .32 : 1;
        material.depthWrite = !stale[id];
      }
      mesh.updateMatrixWorld(true); skeleton.update();
    },
    dispose() { geometry.dispose(); materials.forEach((m) => m.dispose()); bumpMap?.dispose(); roughnessMap?.dispose(); skeleton.dispose(); },
  };
}
