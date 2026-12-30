import { readdir, readFile } from 'node:fs/promises'
import { basename, dirname, extname, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRequire } from 'node:module'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
const ts = createRequire(resolve(root, 'apps/client/package.json'))('typescript')
const sourceRoots = [
  'apps/client',
  'apps/backstage-admin'
]
const extensions = new Set(['.ts', '.tsx', '.js', '.jsx', '.mjs', '.cjs', '.vue', '.html', '.css', '.scss'])
const excluded = new Set(['node_modules', 'dist', 'build', 'coverage', '__tests__', 'test', 'tests', 'e2e', 'generated', 'locales', '.expo', '.next', '.turbo', '.cache', 'storybook-static'])
const generatedFiles = new Set(['auto-imports.d.ts', 'components.d.ts'])
const violations = []
let scannedFiles = 0

async function collectFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true })
  const files = []
  for (const entry of entries) {
    if (entry.isDirectory() && !excluded.has(entry.name)) {
      files.push(...await collectFiles(resolve(directory, entry.name)))
      continue
    }
    if (!entry.isFile() || !extensions.has(extname(entry.name))) continue
    if (basename(entry.name).startsWith('generated.') || generatedFiles.has(entry.name) || /\.(test|spec)\.[^.]+$/.test(entry.name)) continue
    files.push(resolve(directory, entry.name))
  }
  return files
}

function countLines(source) {
  const lines = source.split(/\r?\n/).length
  return source.endsWith('\n') ? lines - 1 : lines
}

function getFunctionName(node) {
  if (node.name?.getText) return node.name.getText()
  if (ts.isVariableDeclaration(node.parent) && node.parent.name) return node.parent.name.getText()
  return ts.SyntaxKind[node.kind]
}

function isFunctionNode(node) {
  return ts.isFunctionDeclaration(node)
    || ts.isMethodDeclaration(node)
    || ts.isConstructorDeclaration(node)
    || ts.isGetAccessor(node)
    || ts.isSetAccessor(node)
    || ts.isArrowFunction(node)
    || ts.isFunctionExpression(node)
}

function reportSyntaxDiagnostics(file, sourceFile, lineOffset) {
  for (const diagnostic of sourceFile.parseDiagnostics) {
    const position = sourceFile.getLineAndCharacterOfPosition(diagnostic.start ?? 0)
    violations.push({ file, line: lineOffset + position.line + 1, message: 'TypeScript/JavaScript syntax error' })
  }
}

function inspectFunctionNode(node, sourceFile, file, lineOffset) {
  if (!isFunctionNode(node)) return
  const start = sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile)).line
  const end = sourceFile.getLineAndCharacterOfPosition(node.end).line
  const lineCount = end - start + 1
  if (lineCount > 20) {
    violations.push({
      file,
      line: lineOffset + start + 1,
      message: 'function ' + getFunctionName(node) + ' has ' + lineCount + ' lines; maximum is 20'
    })
  }
}

function reportComments(file, source, sourceFile, lineOffset, scriptKind) {
  const languageVariant = scriptKind === ts.ScriptKind.TSX || scriptKind === ts.ScriptKind.JSX ? ts.LanguageVariant.JSX : ts.LanguageVariant.Standard
  const scanner = ts.createScanner(ts.ScriptTarget.Latest, false, languageVariant, source)
  let token = scanner.scan()
  while (token !== ts.SyntaxKind.EndOfFileToken) {
    if (token === ts.SyntaxKind.SingleLineCommentTrivia || token === ts.SyntaxKind.MultiLineCommentTrivia) {
      const comment = source.slice(scanner.getTokenPos(), scanner.getTextPos())
      if (!comment.startsWith('/// <reference ')) {
        const position = sourceFile.getLineAndCharacterOfPosition(scanner.getTokenPos())
        violations.push({ file, line: lineOffset + position.line + 1, message: 'comments are forbidden by CODE_PRICEPLES' })
      }
    }
    token = scanner.scan()
  }
}

function reportMarkupComments(file, source, pattern) {
  for (const match of source.matchAll(pattern)) {
    const line = countLines(source.slice(0, match.index ?? 0))
    violations.push({ file, line, message: 'comments are forbidden by CODE_PRICEPLES' })
  }
}

function reportVueStyleComments(file, source) {
  const stylePattern = /<style(?:\s[^>]*)?>([\s\S]*?)<\/style>/g
  for (const styleMatch of source.matchAll(stylePattern)) {
    const styleOffset = (styleMatch.index ?? 0) + styleMatch[0].indexOf(styleMatch[1])
    for (const commentMatch of styleMatch[1].matchAll(/\/\*[\s\S]*?\*\//g)) {
      const line = countLines(source.slice(0, styleOffset + (commentMatch.index ?? 0)))
      violations.push({ file, line, message: 'comments are forbidden by CODE_PRICEPLES' })
    }
  }
}

function inspectScript(file, source, lineOffset, scriptKind) {
  const sourceFile = ts.createSourceFile(file, source, ts.ScriptTarget.Latest, true, scriptKind)
  reportSyntaxDiagnostics(file, sourceFile, lineOffset)
  reportComments(file, source, sourceFile, lineOffset, scriptKind)
  function visit(node) {
    inspectFunctionNode(node, sourceFile, file, lineOffset)
    ts.forEachChild(node, visit)
  }
  visit(sourceFile)
}

function inspectVueScripts(file, source) {
  reportMarkupComments(file, source, /<!--[\s\S]*?-->/g)
  reportVueStyleComments(file, source)
  const scriptPattern = /<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g
  for (const match of source.matchAll(scriptPattern)) {
    const start = match.index ?? 0
    const lineOffset = countLines(source.slice(0, start)) - 1
    const attributes = match[0].slice(0, match[0].indexOf('>'))
    const kind = /lang=["']tsx["']/.test(attributes) ? ts.ScriptKind.TSX : ts.ScriptKind.TS
    inspectScript(file, match[1], lineOffset, kind)
  }
}

function inspectFileSize(file, source) {
  const lines = countLines(source)
  if (lines > 500) {
    violations.push({ file, line: 1, message: 'file has ' + lines + ' lines; maximum is 500' })
  }
}

function scriptKindFor(extension) {
  if (extension === '.tsx' || extension === '.jsx') return ts.ScriptKind.TSX
  if (extension === '.js' || extension === '.mjs' || extension === '.cjs') return ts.ScriptKind.JS
  return ts.ScriptKind.TS
}

async function inspectFile(file) {
  const source = await readFile(file, 'utf8')
  inspectFileSize(file, source)
  const extension = extname(file)
  if (extension === '.css' || extension === '.scss') {
    reportMarkupComments(file, source, /\/\*[\s\S]*?\*\//g)
    return
  }
  if (extension === '.html' || extension === '.vue') {
    inspectVueScripts(file, source)
    return
  }
  inspectScript(file, source, 0, scriptKindFor(extension))
}

for (const sourceRoot of sourceRoots) {
  const files = await collectFiles(resolve(root, sourceRoot))
  for (const file of files) {
    await inspectFile(file)
    scannedFiles++
  }
}

if (violations.length) {
  for (const violation of violations) {
    process.stderr.write(relative(root, violation.file) + ':' + violation.line + ' ' + violation.message + '\n')
  }
  process.stderr.write('Code quality gate failed with ' + violations.length + ' violation(s) across ' + scannedFiles + ' files.\n')
  process.exitCode = 1
} else {
  process.stdout.write('Code quality gate passed: ' + scannedFiles + ' source files; files <= 500 lines and functions <= 20 lines.\n')
}
