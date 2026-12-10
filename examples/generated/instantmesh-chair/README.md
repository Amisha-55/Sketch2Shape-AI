# Genuine Kaggle chair output

Copy/extract the user's actual Zero123++ + TencentARC InstantMesh result here:

- model.glb: preferred viewer import.
- model.obj: preserve the original Kaggle OBJ.
- multiview.png: genuine six-view image evidence.
- Original downloaded ZIP and run/config/log/metrics files, if available.

These are externally generated, precomputed Kaggle results, not local FastAPI inference or authored 2D inputs. No model is supplied by this README. Do not copy validator-fixture.glb or outputs/browser-test-jobs meshes here.

Open http://127.0.0.1:8000/ui/ , choose GPU result under IMPORT AS and import the real model.glb. For a technical check from the project root:

```powershell
python -B -m sketch2shape validate-mesh .\examples\generated\instantmesh-chair\model.glb
```

Do not infer AI provenance or visual quality solely from mesh validity. Preserve the unmodified original outputs and inspect all sides. The app's exported OBJ can differ in packaging/appearance from the original Kaggle OBJ.

## Verified supplied files

The actual GLB and OBJ have 27904 vertices and 55808 triangles, are watertight and spatially 3D. Appearance is vertex colors rather than embedded UV image textures. See validation.json for hashes and reports. The original ZIP contains the three output files only, without GPU run logs or timing/memory reports.

Choose **-Z-up** in the viewer for this export. This display-only setting does not alter downloads. The actual model passed local API import, Chrome rendering, orbit/reset/wireframe interactions and GLB/OBJ download checks. The GLB download is byte-identical to model.glb. The screenshot evidence is under outputs/demo-verification/ and depicts this genuine model, not a test fixture.
