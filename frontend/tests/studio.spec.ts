import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";

test("empty studio is honest and responsive",async({page})=>{
 await page.goto("/ui/");await expect(page.getByText("Local backend connected")).toBeVisible();
 await expect(page.getByText("No sample model is loaded.")).toBeVisible();
 await expect(page.getByRole("button",{name:/Generate/})).toBeDisabled();
 await expect(page.getByText("Live generation requires a connected GPU service")).toBeVisible();
 await page.screenshot({path:"test-results/studio-empty.png",fullPage:true});
 await page.setViewportSize({width:390,height:844});
 expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBeTruthy();
});

test("draw, prepare, retain optional guidance, and download GPU request",async({page})=>{
 await page.goto("/ui/");await expect(page.getByText("Local backend connected")).toBeVisible();
 await page.getByRole("tab",{name:"Draw a sketch"}).click();
 const bounds=await page.getByLabel("Sketch drawing canvas").boundingBox();expect(bounds).toBeTruthy();
 await page.mouse.move(bounds!.x+50,bounds!.y+50);await page.mouse.down();
 await page.mouse.move(bounds!.x+150,bounds!.y+160,{steps:12});await page.mouse.up();
 await page.getByLabel("Add a little direction").fill("wooden chair");
 await page.getByRole("button",{name:"Prepare manual GPU request"}).click();
 await expect(page.getByText("Sketch prepared. Download your request and continue in Kaggle.")).toBeVisible();
 await expect(page.getByText("No text guidance has been applied yet.")).toBeVisible();
 const [download]=await Promise.all([page.waitForEvent("download"),page.getByRole("link",{name:/Download GPU request/}).click()]);
 expect(download.suggestedFilename()).toBe("sketch2shape-request.zip");
 await expect(page.getByRole("img",{name:"CV-prepared sketch"})).toBeVisible();
});

test("import/export viewer works with an explicitly labeled validation fixture",async({page},testInfo)=>{
 const path=testInfo.outputPath("validator-fixture.glb");
 execFileSync("python",["-B","-c","import pathlib,sys,trimesh;pathlib.Path(sys.argv[1]).write_bytes(trimesh.creation.box(extents=(1,2,3)).export(file_type='glb'))",path]);
 await page.goto("/ui/");await expect(page.getByText("Local backend connected")).toBeVisible();
 await page.getByLabel("IMPORT AS").selectOption("sample");
 await page.getByLabel("Import 3D model").setInputFiles(path);
 await expect(page.getByText(/PRECOMPUTED SAMPLE \/ TEST ASSET/)).toBeVisible();
 await expect(page.getByTestId("viewer").locator("canvas")).toBeVisible();
 await expect(page.getByText("Loading imported geometry...")).not.toBeVisible();
 await page.getByLabel("Model up axis").selectOption("-Z");
 await expect(page.getByLabel("Model up axis")).toHaveValue("-Z");
 await expect(page.getByRole("alert")).toHaveCount(0);
 const [download]=await Promise.all([page.waitForEvent("download"),page.getByRole("link",{name:/^GLB/,exact:true}).click()]);
 expect(download.suggestedFilename()).toBe("model.glb");
 await page.getByLabel("Material appearance").selectOption("solid");
 await expect(page.getByLabel("Material appearance")).toHaveValue("solid");
 await page.getByLabel("Material appearance").selectOption("original");
 await page.getByRole("button",{name:"Wireframe"}).click();
 await expect(page.getByRole("button",{name:"Wireframe"})).toHaveAttribute("aria-pressed","true");
 await page.screenshot({path:"test-results/viewer-fixture-only.png",fullPage:true});
});


test("automatic GPU polling and viewer loading (mock transport only)",async({page},testInfo)=>{
 const path=testInfo.outputPath("gpu-adapter-test-fixture.glb");
 execFileSync("python",["-B","-c","import pathlib,sys,trimesh;pathlib.Path(sys.argv[1]).write_bytes(trimesh.creation.icosphere(subdivisions=1).export(file_type='glb'))",path]);
 const id="a".repeat(32);let polls=0;
 await page.route("**/api/generate",route=>route.fulfill({status:202,json:{job_id:id,status:"queued"}}));
 await page.route(`**/api/generate/${id}/status`,route=>{polls++;return route.fulfill({json:polls===1?{job_id:id,status:"processing",stage:"multiview"}:{job_id:id,status:"completed",stage:"export",model_url:`/api/generate/${id}/files/model.glb`,obj_url:null,mesh_report:{vertices:42,faces:80,watertight:true,textured_meshes:0}}});});
 await page.route(`**/api/generate/${id}/files/model.glb`,route=>route.fulfill({path,contentType:"model/gltf-binary"}));
 await page.goto("/ui/");
 await page.getByLabel("Upload sketch",{exact:true}).setInputFiles("../examples/inputs/chair.png");
 await page.getByRole("button",{name:"Generate 3D"}).click();
 await expect(page.getByText(/LIVE GPU SERVICE RESULT/)).toBeVisible();
 await expect(page.getByTestId("viewer").locator("canvas")).toBeVisible();
 await expect(page.getByRole("link",{name:/^GLB/})).toBeVisible();
 expect(polls).toBeGreaterThanOrEqual(2);
});

test("GPU failure displays actual error without loading a sample (mock transport only)",async({page})=>{
 const id="b".repeat(32);
 await page.route("**/api/generate",route=>route.fulfill({status:202,json:{job_id:id,status:"queued"}}));
 await page.route(`**/api/generate/${id}/status`,route=>route.fulfill({json:{job_id:id,status:"failed",stage:"preprocessing",error:"Foreground requires review."}}));
 await page.goto("/ui/");
 await page.getByLabel("Upload sketch",{exact:true}).setInputFiles("../examples/inputs/chair.png");
 await page.getByRole("button",{name:"Generate 3D"}).click();
 await expect(page.getByRole("alert")).toHaveText("Foreground requires review.");
 await expect(page.getByTestId("viewer").locator("canvas")).toHaveCount(0);
});
