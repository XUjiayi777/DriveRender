import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const width = 1280, height = 626, duration = 10;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(width, height);
renderer.setPixelRatio(1);
renderer.setClearColor(0xffffff);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.25;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, width / height, .1, 150);
camera.up.set(0, 0, 1);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), .04).texture;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8b9ca7, 2.4));
const sun = new THREE.DirectionalLight(0xfff5dd, 3);
sun.position.set(-6, -5, 14); scene.add(sun);

const [buffer, settings, carAsset, surfaceAsset] = await Promise.all([
  fetch('./cloud.bin').then(r => r.arrayBuffer()),
  fetch('./scene.json').then(r => r.json()),
  new GLTFLoader().loadAsync('./sedan.glb'),
  new GLTFLoader().loadAsync('./surface.glb'),
]);
const count = new Uint32Array(buffer, 0, 1)[0];
const cloudGeometry = new THREE.BufferGeometry();
cloudGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer, 4, count * 3), 3));
cloudGeometry.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(buffer, 4 + count * 12, count * 4), 4, true));
const cloudMaterial = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, toneMapped: false,
  uniforms: { time: { value: 0 } },
  vertexShader: `attribute vec4 color; varying vec4 vColor; varying float depth; void main(){
    vColor=vec4(pow(color.rgb,vec3(2.2)),color.a); vec4 p=modelViewMatrix*vec4(position,1.); depth=position.y;
    gl_Position=projectionMatrix*p; gl_PointSize=clamp(58./-p.z,1.1,4.2);
  }`,
  fragmentShader: `uniform float time; varying vec4 vColor; varying float depth; void main(){
    float d=length(gl_PointCoord-.5); if(d>.5)discard;
    float phase=fract(depth/42.-time/10.);
    float scan=pow(max(0.,1.-abs(phase-.5)*14.),2.);
    vec3 color=mix(vColor.rgb,vec3(1.,.77,.12),scan*.12);
    gl_FragColor=vec4(color,vColor.a*smoothstep(.5,.24,d));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`,
});
scene.add(new THREE.Points(cloudGeometry, cloudMaterial));
const surface = surfaceAsset.scene;
surface.traverse(obj => {
  if (!obj.isMesh) return;
  const texture = obj.material.emissiveMap || obj.material.map;
  obj.material = new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide });
});
scene.add(surface);

const car = new THREE.Group();
car.rotation.z = Math.PI;
const sedan = carAsset.scene;
sedan.rotation.x = Math.PI / 2;
sedan.scale.setScalar(1.3);
sedan.traverse(obj => {
  if (!obj.isMesh) return;
  for (const m of Array.isArray(obj.material) ? obj.material : [obj.material]) {
    if (m.name === 'Paint_Blue') {
      m.color.set('#171b1f'); m.metalness = .52; m.roughness = .29; m.envMapIntensity = .42;
    }
    if (/Tail|Brake/i.test(m.name)) { m.emissive?.set('#d3150d'); m.emissiveIntensity = 1.1; }
  }
});
car.add(sedan); scene.add(car);

const shadowCanvas = document.createElement('canvas'); shadowCanvas.width = shadowCanvas.height = 128;
const ctx = shadowCanvas.getContext('2d');
const gradient = ctx.createRadialGradient(64,64,8,64,64,64);
gradient.addColorStop(0,'rgba(20,30,35,.5)'); gradient.addColorStop(1,'rgba(20,30,35,0)');
ctx.fillStyle=gradient; ctx.fillRect(0,0,128,128);
const shadow = new THREE.Mesh(new THREE.PlaneGeometry(4.3,8.2), new THREE.MeshBasicMaterial({map:new THREE.CanvasTexture(shadowCanvas),transparent:true,depthWrite:false}));
shadow.position.set(0,0,-.025); scene.add(shadow);

const origins = [new THREE.Vector3(-.82,2.6,1.03),new THREE.Vector3(.82,2.6,1.03)];
const outline = settings.outline.map(p => new THREE.Vector3(...p));
const beamMaterial = new THREE.MeshBasicMaterial({color:0xffcc20,transparent:true,opacity:.16,toneMapped:false,side:THREE.DoubleSide,depthWrite:false});
const beams = new THREE.Group();
for(const origin of origins) {
  const vertices=[];
  for(let i=0;i<outline.length-1;i++) vertices.push(...origin,...outline[i],...outline[i+1]);
  const geometry=new THREE.BufferGeometry(); geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
  beams.add(new THREE.Mesh(geometry,beamMaterial));
}
scene.add(beams);
for(const origin of origins){
  const target=new THREE.Vector3(.05,27.7,2.35);
  const direction=target.clone().sub(origin),length=direction.length();
  for(let shell=0;shell<7;shell++){
    const cone=new THREE.Mesh(new THREE.ConeGeometry(.55+shell*.28,length,24,1,true),new THREE.MeshBasicMaterial({color:0xffc414,transparent:true,opacity:.023,side:THREE.DoubleSide,depthWrite:false,toneMapped:false}));
    cone.position.copy(origin).addScaledVector(direction,.5);
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),direction.clone().normalize().negate());
    scene.add(cone);
  }
}

const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(outline),new THREE.LineBasicMaterial({color:0xffc400,transparent:true,opacity:.8}));
scene.add(line);
for(let i=0;i<outline.length;i++) {
  const edge=new THREE.LineCurve3(outline[i],outline[(i+1)%outline.length]);
  for(const [radius,opacity] of [[.055,.95],[.14,.18]]) {
    const rim=new THREE.Mesh(new THREE.TubeGeometry(edge,1,radius,6,false),new THREE.MeshBasicMaterial({color:0xffcb13,transparent:true,opacity,depthWrite:false,depthTest:false,toneMapped:false}));
    rim.renderOrder=5;scene.add(rim);
  }
}
for(const origin of origins)for(const index of [0,1,3,4]){
  const ray=new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(origin,outline[index]),1,.045,5,false),new THREE.MeshBasicMaterial({color:0xffcf20,transparent:true,opacity:.10,depthWrite:false,toneMapped:false}));
  scene.add(ray);
}
// Small light packets travel along the volume, rather than translating the image.
const lights = new THREE.Group(); const packets=[];
for(let i=0;i<30;i++) {
  const material=new THREE.MeshBasicMaterial({color:0xffd344,transparent:true,opacity:.12,depthWrite:false});
  const dot=new THREE.Mesh(new THREE.SphereGeometry(.035,5,4),material);
  lights.add(dot); packets.push(dot);
}
scene.add(lights);

window.renderFrame = time => {
  const phase=2*Math.PI*time/duration;
  camera.position.set(6+1.5*Math.sin(phase),-13+.45*(1-Math.cos(phase)),5.2+.15*Math.sin(phase));
  camera.lookAt(1,13.7,1.1);
  beamMaterial.opacity=.008+.006*(.5+.5*Math.sin(phase*2));
  line.material.opacity=.72+.18*Math.sin(phase*2);
  cloudMaterial.uniforms.time.value=time;
  packets.forEach((dot,i)=>{
    const t=(i/30+time/duration*2)%1;
    const origin=origins[i%2],target=outline[i%outline.length];
    dot.position.copy(origin).lerp(target,t);
    dot.material.opacity=Math.sin(t*Math.PI)*.24;
  });
  renderer.render(scene,camera);
};
window.renderFrame(0);
window.teaserReady=true;
