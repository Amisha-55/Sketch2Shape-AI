import { useEffect, useRef, useState } from "react";
export default function SketchCanvas({onChange}:{onChange:(blob:Blob)=>void}) {
 const ref=useRef<HTMLCanvasElement>(null),drawing=useRef(false),history=useRef<ImageData[]>([]);
 const [erase,setErase]=useState(false),[size,setSize]=useState(5);
 const emit=()=>ref.current?.toBlob(blob=>{if(blob)onChange(blob);},"image/png");
 useEffect(()=>{const c=ref.current!,ctx=c.getContext("2d")!;ctx.fillStyle="white";ctx.fillRect(0,0,c.width,c.height);},[]);
 const point=(e:React.PointerEvent<HTMLCanvasElement>)=>{const c=ref.current!,r=c.getBoundingClientRect();return[(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height];};
 return <><div className="draw-tools"><button className={!erase?"selected":""} onClick={()=>setErase(false)}>Brush</button><button className={erase?"selected":""} onClick={()=>setErase(true)}>Eraser</button><label>Size <input aria-label="Brush size" type="range" min="2" max="30" value={size} onChange={e=>setSize(+e.target.value)}/></label><button onClick={()=>{const prev=history.current.pop();if(prev){ref.current!.getContext("2d")!.putImageData(prev,0,0);emit();}}}>Undo</button><button onClick={()=>{const c=ref.current!,ctx=c.getContext("2d")!;history.current.push(ctx.getImageData(0,0,c.width,c.height));ctx.fillStyle="white";ctx.fillRect(0,0,c.width,c.height);emit();}}>Clear</button></div>
 <canvas ref={ref} width="640" height="512" className="sketch-canvas" aria-label="Sketch drawing canvas"
 onPointerDown={e=>{const c=ref.current!,ctx=c.getContext("2d")!;history.current.push(ctx.getImageData(0,0,c.width,c.height));if(history.current.length>20)history.current.shift();c.setPointerCapture(e.pointerId);drawing.current=true;const[x,y]=point(e);ctx.strokeStyle=erase?"white":"#16251c";ctx.fillStyle=ctx.strokeStyle;ctx.lineWidth=erase?size*3:size;ctx.lineCap="round";ctx.lineJoin="round";ctx.beginPath();ctx.arc(x,y,ctx.lineWidth/2,0,Math.PI*2);ctx.fill();ctx.beginPath();ctx.moveTo(x,y);}}
 onPointerMove={e=>{if(!drawing.current)return;const[x,y]=point(e);const ctx=ref.current!.getContext("2d")!;ctx.lineTo(x,y);ctx.stroke();}}
 onPointerUp={()=>{drawing.current=false;emit();}} onPointerCancel={()=>{drawing.current=false;emit();}}/>
 <p className="hint">Draw one object with clear edges. Keep the legs, handles and openings visible.</p></>;
}
