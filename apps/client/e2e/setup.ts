jest.setTimeout(120000)

if (process.env.E2E_SKIP === '1') {
  global.describe = global.describe.skip
}
