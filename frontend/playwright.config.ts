import { defineConfig } from "@playwright/test";
import { existsSync } from "node:fs";
const chrome="C:/Program Files/Google/Chrome/Application/chrome.exe";
export default defineConfig({testDir:"./tests",timeout:45000,workers:1,use:{baseURL:"http://127.0.0.1:8765",viewport:{width:1440,height:1100},headless:true,launchOptions:{executablePath:process.env.BROWSER_EXECUTABLE||(existsSync(chrome)?chrome:undefined),args:["--use-angle=swiftshader","--enable-unsafe-swiftshader"]}},webServer:{command:"python -B -m uvicorn sketch2shape.api:app --host 127.0.0.1 --port 8765",cwd:"..",url:"http://127.0.0.1:8765/api/app/capabilities",reuseExistingServer:false,env:{SKETCH2SHAPE_DATA_DIR:"outputs/browser-test-jobs"},timeout:30000}});
