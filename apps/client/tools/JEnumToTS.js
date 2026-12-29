const fs = require('node:fs')
const path = require('node:path')
const dotenv = require('dotenv')

dotenv.config({ path: path.resolve(__dirname, '../.env.development') })
dotenv.config({ path: path.resolve(__dirname, '../.env.local') })

const javaEnumsRootDir = path.resolve(__dirname, process.env.BACKEND_API_ROOT_DIR || '../../backend-api')
const tsEnumsRootDir = path.resolve(__dirname, '../src/generated/')

function getEnumOutputPath(fullPath) {
  const relativePath = path.relative(javaEnumsRootDir, fullPath)
  const outputDir = path.join(tsEnumsRootDir, path.dirname(relativePath))
  const outputName = path.basename(fullPath, '.java') + '.ts'
  return { relativePath, outputPath: path.join(outputDir, outputName) }
}

function writeEnumFile(fullPath, javaEnum) {
  const { relativePath, outputPath } = getEnumOutputPath(fullPath)
  fs.mkdirSync(path.dirname(outputPath), { recursive: true })
  fs.writeFileSync(outputPath, javaEnum)
  console.log(`Converted ${relativePath} to ${outputPath}`)
}

function processJavaEnumFile(fullPath) {
  const javaEnum = fs.readFileSync(fullPath, 'utf8')
  const tsEnum = convertJavaEnumToTs(javaEnum)
  if (!tsEnum) return false
  writeEnumFile(fullPath, tsEnum)
  return true
}

function processJavaEnumEntry(dir, entry) {
  const fullPath = path.join(dir, entry.name)
  if (entry.isDirectory()) return processJavaEnumFiles(fullPath)
  if (path.extname(entry.name) !== '.java') return false
  return processJavaEnumFile(fullPath)
}

function processJavaEnumFiles(dir) {
  const entries = fs.readdirSync(dir, { withFileTypes: true })
  return entries.reduce((found, entry) => processJavaEnumEntry(dir, entry) || found, false)
}

function getEnumName(javaEnum) {
  return javaEnum.match(/public enum (\w+)/)?.[1] ?? null
}

function getEnumValuesBlock(javaEnum) {
  return javaEnum.match(/{([\s\S]+?)}/)?.[1].trim() ?? null
}

function parseEnumParams(value) {
  return value.split(',').map(param => param.trim().replace(/^"(.*)"$/, '$1'))
}

function normalizeEnumNumber(value) {
  return /^(-)?\d+[LFD]/.test(value) ? value.slice(0, -1) : value
}

function convertEnumValue(line) {
  const match = line.match(/^(\w+)\(([^)]+)\)[,]?/)
  if (!match) return null
  const params = parseEnumParams(match[2])
  if (params.length === 1) return `    ${match[1]} = ${normalizeEnumNumber(params[0])},`
  if (params.length === 2) return `    ${match[1]} = "${params[0]}",`
  return null
}

function buildTypeScriptEnum(enumName, enumValuesBlock) {
  const values = enumValuesBlock.split('\n').map(line => convertEnumValue(line.trim())).filter(Boolean)
  return `export enum ${enumName} {\n${values.join('\n')}\n}\n`
}

function convertJavaEnumToTs(javaEnum) {
  const enumName = getEnumName(javaEnum)
  const enumValuesBlock = getEnumValuesBlock(javaEnum)
  if (!enumName || !enumValuesBlock) return null
  return buildTypeScriptEnum(enumName, enumValuesBlock)
}

if (processJavaEnumFiles(javaEnumsRootDir)) {
  console.log('TypeScript enums generated successfully.')
} else {
  console.log('No valid enums found. No files or directories were generated.')
}
