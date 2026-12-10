import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

export default function Viewer({url}:{url:string|null}) {
  const host=useRef<HTMLDivElement>(null);
  const [error,setError]=useState(""); const [loading,setLoading]=useState(false);
  const [wire,setWire]=useState(false); const reset=useRef<()=>void>(()=>{});
  const [solid,setSolid]=useState(false);
  const [upAxis,setUpAxis]=useState<"Y"|"Z"|"-Z">("Y");
  useEffect(()=>{
    setError("");if(!url){setLoading(false);return;}
    if(!host.current) return;
    const element=host.current; const abort=new AbortController();let disposed=false;
    let renderer:THREE.WebGLRenderer;
    try { renderer=new THREE.WebGLRenderer({antialias:true,alpha:true}); }
    catch {setError("WebGL is unavailable. You can still download the validated model.");return;}
    setError("");setLoading(true);renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
    renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;
    renderer.setClearColor(0xecefe8,1);element.appendChild(renderer.domElement);
    const scene=new THREE.Scene();const camera=new THREE.PerspectiveCamera(42,1,0.01,100);
    const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;
    scene.add(new THREE.HemisphereLight(0xffffff,0x566254,3));
    const key=new THREE.DirectionalLight(0xfff8e8,3);key.position.set(3,5,4);scene.add(key);
    const fill=new THREE.DirectionalLight(0xdceaff,1.5);fill.position.set(-4,2,-3);scene.add(fill);
    const grid=new THREE.GridHelper(8,32,0xbac4b8,0xd8ded3);grid.position.y=-1.1;scene.add(grid);
    reset.current=()=>{camera.position.set(3,2.2,3.6);controls.target.set(0,0,0);controls.update();};reset.current();
    const resize=()=>{const w=element.clientWidth,h=element.clientHeight;renderer.setSize(w,h);camera.aspect=w/Math.max(h,1);camera.updateProjectionMatrix();};
    const observer=new ResizeObserver(resize);observer.observe(element);resize();
    let frame=0;const animate=()=>{if(disposed)return;controls.update();renderer.render(scene,camera);frame=requestAnimationFrame(animate);};animate();
    const manager=new THREE.LoadingManager();
    manager.setURLModifier(value=>{if(value.startsWith("blob:")||value.startsWith("data:"))return value;throw new Error("External model resources are not allowed.");});
    const loaded=(object:THREE.Object3D)=>{
      if(disposed){object.traverse(o=>{if(o instanceof THREE.Mesh)o.geometry.dispose();});return;}
      object.traverse(o=>{if(o instanceof THREE.Mesh){if(solid){const previous=Array.isArray(o.material)?o.material:[o.material];o.material=new THREE.MeshStandardMaterial({color:0xb7c7b5,roughness:0.65,metalness:0,side:THREE.DoubleSide,vertexColors:false,transparent:false,opacity:1});for(const material of previous){for(const value of Object.values(material)){if(value instanceof THREE.Texture)value.dispose();}material.dispose();}}const materials=Array.isArray(o.material)?o.material:[o.material];for(const material of materials){if("wireframe" in material)(material as THREE.MeshStandardMaterial).wireframe=wire;}}});
      const box=new THREE.Box3().setFromObject(object),center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3());
      object.position.sub(center);const group=new THREE.Group();group.add(object);group.scale.setScalar(2/Math.max(size.x,size.y,size.z));group.rotation.x=upAxis==="Z"?-Math.PI/2:upAxis==="-Z"?Math.PI/2:0;scene.add(group);setLoading(false);
    };
    fetch(url,{signal:abort.signal}).then(async response=>{
      if(!response.ok)throw new Error("Model download failed.");const buffer=await response.arrayBuffer();
      new GLTFLoader(manager).parse(buffer,"",gltf=>loaded(gltf.scene),()=>{setError("The 3D viewer could not parse this GLB.");setLoading(false);});
    }).catch(e=>{if(!disposed&&e.name!=="AbortError"){setError(e.message);setLoading(false);}});
    return()=>{disposed=true;abort.abort();cancelAnimationFrame(frame);observer.disconnect();controls.dispose();scene.traverse(o=>{if(o instanceof THREE.Mesh||o instanceof THREE.LineSegments){o.geometry.dispose();for(const mat of (Array.isArray(o.material)?o.material:[o.material])){for(const value of Object.values(mat)){if(value instanceof THREE.Texture)value.dispose();}mat.dispose();}}});renderer.dispose();renderer.forceContextLoss();renderer.domElement.remove();};
  },[url,wire,upAxis,solid]);
  return <div className="viewer-shell"><div className="viewer-canvas" ref={host} data-testid="viewer"/>
    {!url&&<div className="empty-view"><div className="orbit-mark">&#9676;</div><h3>Your next dimension.</h3><p>Import a genuine GPU-generated GLB or OBJ to explore it here.</p><span>No sample model is loaded.</span></div>}
    {loading&&<div className="viewer-message" role="status">Loading imported geometry...</div>}
    {error&&<div className="viewer-message error" role="alert">{error}</div>}
    {url&&<><div className="viewer-tools"><select aria-label="Model up axis" value={upAxis} onChange={e=>setUpAxis(e.target.value as "Y"|"Z"|"-Z")}><option value="Y">Y-up</option><option value="Z">Z-up</option><option value="-Z">-Z-up</option></select><select aria-label="Material appearance" value={solid?"solid":"original"} onChange={e=>setSolid(e.target.value==="solid")}><option value="original">Original Appearance</option><option value="solid">Solid Material</option></select><button onClick={()=>reset.current()}>Reset view</button><button aria-pressed={wire} onClick={()=>setWire(!wire)}>Wireframe</button></div><div className="viewer-hint">Drag to orbit / Scroll to zoom / Right-drag to pan</div></>}
  </div>;
}
