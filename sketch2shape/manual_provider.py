"""Local manual GPU handoff. Never invokes a hosted API or claims live generation."""
import asyncio
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from uuid import uuid4
import zipfile

from .errors import InputError, ProviderUnavailable
from .mesh_validation import MAX_MESH_BYTES, validate_mesh_bytes
from .preprocessing import decode_image, prepare_sketch, validate_prompt
from .providers import Capabilities, JobState, JobStatus, ProviderJob, ReconstructionRequest, RemoteArtifact


class ManualKaggleProvider:
    name = "kaggle-manual"
    capabilities = Capabilities(formats=frozenset({"glb", "obj"}), textures=False)

    def __init__(self, root: Path):
        self.root = Path(root)

    def directory(self, identifier):
        if not re.fullmatch(r"[a-f0-9]{32}", identifier): raise InputError("Invalid job ID.")
        path = self.root / identifier
        if not (path / "job.json").is_file(): raise FileNotFoundError("Job not found.")
        return path

    def read(self, identifier):
        return json.loads((self.directory(identifier)/"job.json").read_text())

    def write(self, directory, record):
        temporary = directory/"job.json.tmp"
        temporary.write_text(json.dumps(record,indent=2)+"\n")
        temporary.replace(directory/"job.json")

    async def submit(self, request: ReconstructionRequest) -> ProviderJob:
        if request.require_texture or request.appearance_prompt:
            raise ProviderUnavailable("Manual reconstruction supports vertex colors; prompts belong to the separate refinement stage.")
        decode_image(request.image_png)
        identifier = uuid4().hex
        path = self.root/identifier; path.mkdir(parents=True)
        (path/"prepared.png").write_bytes(request.image_png)
        self.write(path, {"id":identifier,"provider":self.name,"model":request.model,
            "state":JobState.QUEUED,"stage":"awaiting_gpu","origin":"manual_gpu_request",
            "prepared_sha256":hashlib.sha256(request.image_png).hexdigest(),
            "prompt":"","prompt_applied":False,"live_inference":False,
            "generation_verified":False,"visual_review":"pending","artifacts":{}})
        return ProviderJob(identifier,self.name,request.model)

    async def poll(self, job):
        if job.provider != self.name: raise InputError("Job belongs to another provider.")
        record = self.read(job.id)
        # An import is an available artifact, not verified generation from this sketch.
        state=JobState(record["state"])
        artifact=RemoteArtifact(f"{job.id}/model.glb","glb") if state==JobState.SUCCEEDED else None
        return JobStatus(state,artifact=artifact)

    async def download(self, artifact, max_bytes):
        identifier, filename = artifact.location.split("/",1)
        if filename not in ("model.glb","model.obj"): raise InputError("Unknown artifact.")
        path = self.directory(identifier)/filename
        if path.stat().st_size > max_bytes: raise InputError("Artifact exceeds download limit.")
        return path.read_bytes()

    async def create(self, data, prompt):
        prompt = validate_prompt(prompt)
        prepared = await asyncio.to_thread(prepare_sketch,data)
        job = await self.submit(ReconstructionRequest(prepared.png,"instant-mesh-large",require_texture=False))
        path = self.directory(job.id)
        (path/"source-input.bin").write_bytes(data)
        decode_image(data).save(path/"original.png")
        (path/"edges.png").write_bytes(prepared.edges_png)
        record = self.read(job.id)
        record.update(input_sha256=prepared.input_sha256,prompt=prompt,
                      next_action="Export request, run genuine GPU stages in Kaggle, then import the resulting GLB/OBJ.")
        self.write(path,record)
        return record

    async def import_model(self, data, extension, *, identifier=None, origin="gpu_result"):
        if origin not in ("gpu_result","sample"): raise InputError("Choose GPU result or sample.")
        if extension not in ("glb","obj"): raise InputError("Import a self-contained GLB or geometry-only OBJ.")
        report = await asyncio.to_thread(validate_mesh_bytes,data,extension,False)
        if identifier is None:
            identifier = uuid4().hex; path = self.root/identifier; path.mkdir(parents=True)
            record={"id":identifier,"provider":self.name,"model":"user-imported",
                    "prompt":"","prompt_applied":False,"live_inference":False,"artifacts":{}}
        else:
            path=self.directory(identifier);record=self.read(identifier)
        if (path/"model.glb").exists() or (path/"model.obj").exists():
            raise InputError("This job already contains a model. Import as a new asset to preserve it.")
        # Preserve original bytes; derived export is an explicit format conversion.
        (path/("source-model."+extension)).write_bytes(data)
        (path/("model."+extension)).write_bytes(data)
        import trimesh
        mesh = trimesh.load_scene(BytesIO(data),file_type=extension,process=False,resolver=None)
        other = "obj" if extension=="glb" else "glb"
        converted = mesh.to_mesh().export(file_type="obj", include_texture=False) if other == "obj" else mesh.export(file_type="glb")
        if isinstance(converted,str):converted=converted.encode("utf-8")
        await asyncio.to_thread(validate_mesh_bytes,converted,other,False)
        (path/("model."+other)).write_bytes(converted)
        record.update(state=JobState.SUCCEEDED,stage="imported",origin=origin,
            generation_verified=False,input_match="not_verified",visual_review="pending",
            mesh_report=report.to_dict(),artifacts={"glb":"model.glb","obj":"model.obj"},
            export_note="Vertex colors may be supported; OBJ export has no UV/MTL image textures.",
            next_action="Inspect all sides. Import validates geometry, not AI provenance or input fidelity.")
        self.write(path,record);return record

    async def import_refinement(self, identifier, data):
        path=self.directory(identifier);record=self.read(identifier)
        if record.get("stage")=="imported" or (path/"refined.png").exists():
            raise InputError("Create a new request to preserve the existing result/refinement.")
        image=await asyncio.to_thread(decode_image,data)
        image.save(path/"refined.png",format="PNG")
        record.update(refinement_imported=True,refinement_verified=False,
                      refinement_sha256=hashlib.sha256((path/"refined.png").read_bytes()).hexdigest())
        self.write(path,record);return record

    def bundle(self, identifier):
        path=self.directory(identifier);record=self.read(identifier)
        output=BytesIO()
        with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED) as zip:
            zip.writestr("request.json",json.dumps({**record,"schema":1,"workflow":"manual GPU handoff",
                "instructions":"Use the genuine ControlNet/InstantMesh scripts in Kaggle. This ZIP does not run any model. Import GPU results separately; never treat a sample as this request's output."},indent=2))
            for name in ("original.png","prepared.png","edges.png","source-input.bin"):
                if (path/name).exists():zip.write(path/name,name)
        return output.getvalue()
