const fs = require("node:fs")
const path = require("node:path")

const EXPORT_PATTERN =
  /^export\s+(?:(type)\s+)?(?:interface|class|enum|const|function|let|var)\s+([A-Za-z0-9_$]+)/gm

async function fixApisIndexBarrel(options = {}) {
  const projectRoot = options.cwd || process.cwd()
  const outputDir = options.outputDir || "src/generated/api"
  const apisDir = path.resolve(projectRoot, outputDir, "apis")
  const modelsDir = path.resolve(projectRoot, outputDir, "models")
  const indexPath = path.join(apisDir, "index.ts")

  if (!fs.existsSync(indexPath)) {
    return null
  }

  const files = (await fs.promises.readdir(apisDir))
    .filter((file) => file.endsWith(".ts") && file !== "index.ts")
    .sort()

  const collect = async (dir) => {
    if (!fs.existsSync(dir)) {
      return []
    }
    const dirFiles = (await fs.promises.readdir(dir)).filter(
      (file) => file.endsWith(".ts") && file !== "index.ts"
    )
    const result = []
    for (const file of dirFiles) {
      const source = await fs.promises.readFile(path.join(dir, file), "utf-8")
      const values = new Set()
      const types = new Set()
      let match
      EXPORT_PATTERN.lastIndex = 0
      while ((match = EXPORT_PATTERN.exec(source))) {
        const name = match[2]
        const typeOnly =
          match[1] === "type" || /^\s*export\s+interface\b/.test(match[0])
        if (typeOnly) {
          types.add(name)
        } else {
          values.add(name)
        }
      }
      result.push({ file, values, types })
    }
    return result
  }

  const apiModules = await collect(apisDir)
  const modelModules = await collect(modelsDir)

  const nameCount = new Map()
  for (const { values, types } of apiModules) {
    for (const name of new Set([...values, ...types])) {
      nameCount.set(name, (nameCount.get(name) || 0) + 1)
    }
  }
  for (const { values, types } of modelModules) {
    for (const name of new Set([...values, ...types])) {
      nameCount.set(name, (nameCount.get(name) || 0) + 1)
    }
  }

  const lines = ["/* tslint:disable */", "/* eslint-disable */"]
  let dropped = 0

  for (const { file, values: allValues, types: allTypes } of apiModules) {
    const base = file.replace(/\.ts$/, "")
    const values = [...allValues].filter((name) => nameCount.get(name) === 1)
    const types = [...allTypes].filter(
      (name) => nameCount.get(name) === 1 && !allValues.has(name)
    )
    dropped += allValues.size + allTypes.size - values.length - types.length

    if (values.length > 0) {
      lines.push(`export { ${values.join(", ")} } from './${base}';`)
    }
    if (types.length > 0) {
      lines.push(`export type { ${types.join(", ")} } from './${base}';`)
    }
  }

  await fs.promises.writeFile(indexPath, lines.join("\n") + "\n")

  return { indexPath, modules: apiModules.length, dropped }
}

module.exports = { fixApisIndexBarrel }

if (require.main === module) {
  const outputDir = process.argv[2] || "src/generated/api"
  fixApisIndexBarrel({ outputDir })
    .then((result) => {
      if (!result) {
        console.log(`No apis/index.ts found under ${outputDir}`)
        return
      }
      console.log(
        `Rewrote ${result.indexPath} (${result.modules} modules, skipped ${result.dropped} ambiguous re-exports).`
      )
    })
    .catch((error) => {
      console.error("fixApisIndexBarrel error:", error)
      process.exit(1)
    })
}
