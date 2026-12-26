const fs = require("node:fs")
const https = require("node:https")
const http = require("node:http")
const { spawn } = require("node:child_process")
const path = require("node:path")
const dotenv = require("dotenv")
const { fixApisIndexBarrel } = require("./fixApiIndexBarrel")

const projectRoot = process.cwd()

function readConfig() {
  const envFiles = (process.env.OPENAPI_ENV_FILES || ".env").split(",")
  for (const file of envFiles) {
    const filePath = path.resolve(projectRoot, file.trim())
    if (fs.existsSync(filePath)) {
      dotenv.config({ path: filePath })
    }
  }

  const apiHostEnv = process.env.OPENAPI_API_HOST_ENV || "VITE_BASE_SERVER_URL"
  const apiDocHostEnv =
    process.env.OPENAPI_API_DOC_HOST_ENV || apiHostEnv
  const defaultHost = process.env.OPENAPI_DEFAULT_HOST || "http://localhost:10081"

  return {
    apiHost: process.env[apiHostEnv] || defaultHost,
    apiDocHost: process.env[apiDocHostEnv] || process.env[apiHostEnv] || defaultHost,
    outputDir: process.env.OPENAPI_OUTPUT_DIR || "src/generated/api",
    runtimeEnvVar:
      process.env.OPENAPI_RUNTIME_ENV_VAR || "import.meta.env.VITE_BASE_SERVER_URL",
    timeout: parseInt(process.env.OPENAPI_TIMEOUT || "180000", 10),
    useNpx: process.env.OPENAPI_USE_NPX === "true",
    apiHostEnvName: apiHostEnv,
  }
}

function getApiDocsUrl(config) {
  return `${config.apiDocHost}/meta/v3/api-docs`
}

function downloadOpenApiDocs(config) {
  const apiDocsUrl = getApiDocsUrl(config)
  const outputPath = path.resolve(projectRoot, config.outputDir, "openapi.json")

  return new Promise((resolve, reject) => {
    const clientReq = (apiDocsUrl.startsWith("https") ? https : http).get(
      apiDocsUrl,
      (clientRes) => {
        let chunks = ""
        clientRes.on("data", (chunk) => {
          chunks += chunk
        })
        clientRes.on("end", async () => {
          const dir = path.dirname(outputPath)
          await fs.promises.mkdir(dir, { recursive: true })
          const requestUrl = new URL(apiDocsUrl)
          const configJSON = JSON.parse(chunks)
          configJSON.servers = configJSON.servers?.map((item) => {
            try {
              const urlStr = item.url === "/" ? requestUrl.origin : item.url
              const url = new URL(urlStr)
              if (url.host === requestUrl.host || item.url === "/") {
                item.url = requestUrl.origin
              }
            } catch {
              item.url = requestUrl.origin
            }
            return item
          })
          await fs.promises.writeFile(outputPath, JSON.stringify(configJSON, null, 2))
          console.log(`OpenAPI docs downloaded and saved to ${outputPath}`)
          resolve(outputPath)
        })
        clientRes.on("error", (err) => reject(err))
        clientRes.on("close", () => console.log("Connection closed"))
      }
    )
    clientReq.on("error", (err) => reject(err))
  })
}

function generateCode(config, inputPath) {
  const output = path.resolve(projectRoot, config.outputDir)
  const args = [
    "generate",
    "-i", inputPath,
    "-g", "typescript-fetch",
    "-o", output,
    "--additional-properties=useSingleRequestParameter=true",
    "--skip-validate-spec",
  ]

  return new Promise((resolve, reject) => {
    const child = spawn("npx", ["@openapitools/openapi-generator-cli", ...args], {
      stdio: "inherit",
      cwd: projectRoot,
      shell: true,
    })

    const timeout = setTimeout(() => {
      child.kill()
      reject(new Error("Time out"))
    }, config.timeout)

    child.on("close", (code) => {
      clearTimeout(timeout)
      if (code === 0) {
        resolve()
      } else {
        reject(new Error(`Generator exited with code: ${code}`))
      }
    })

    child.on("error", (err) => {
      clearTimeout(timeout)
      reject(err)
    })
  })
}

async function readOpenApiConfigFile(config) {
  const outputPath = path.resolve(projectRoot, config.outputDir, "openapi.json")
  const chunks = await fs.promises.readFile(outputPath, "utf-8")
  return JSON.parse(chunks)
}

function findServerUrl(openApiConfig, origin) {
  return openApiConfig.servers?.find((item) => {
    try {
      return item.url.includes(origin)
    } catch {
      return false
    }
  })?.url
}

function buildRuntimeBasePath(config, url, origin) {
  const serverUrl = new URL(url)

  const fallbackHost = (config.apiHost || origin).replace(/\/+$/, "")
  const pathSuffix = serverUrl.pathname === "/" ? "" : serverUrl.pathname
  return `\`\${${config.runtimeEnvVar} || "${fallbackHost}"}${pathSuffix}\``
}

async function readRuntimeFile(config) {
  return fs.promises.readFile(
    path.resolve(projectRoot, config.outputDir, "runtime.ts"),
    "utf-8"
  )
}

async function applyRuntimeBasePath(config, url, origin) {
  const runtimeFileStr = await readRuntimeFile(config)
  const newStr = runtimeFileStr.replace(
    `"${url}"`,
    buildRuntimeBasePath(config, url, origin)
  )
  await fs.promises.writeFile(
    path.resolve(projectRoot, config.outputDir, "runtime.ts"),
    newStr
  )
}

async function customizeCode(config) {
  const openApiConfig = await readOpenApiConfigFile(config)
  try {
    const urlIns = new URL(getApiDocsUrl(config))
    const url = findServerUrl(openApiConfig, urlIns.origin)
    if (!url) {
      console.log("No server URL customization needed.")
      return
    }
    await applyRuntimeBasePath(config, url, urlIns.origin)
  } catch (error) {
    console.log("Skipping server URL customization:", error.message)
  }
}

async function main() {
  const config = readConfig()
  const apiDocsUrl = getApiDocsUrl(config)

  try {
    console.log("Start downloadOpenApiDocs...", apiDocsUrl)
    const downloadedFilePath = await downloadOpenApiDocs(config)
    console.log("End downloadOpenApiDocs...")

    console.log("Start generateCode...")
    await generateCode(config, downloadedFilePath)
    console.log("generateCode done.")

    console.log("Start customize code...")
    await customizeCode(config)
    console.log("Customize code done.")
  } catch (error) {
    console.error("generateCode error:", error)
  }

  try {
    await fixApisIndexBarrel(config)
  } catch (error) {
    console.error("fixApisIndexBarrel error:", error)
  }
}

main().finally(() => process.exit(0))
