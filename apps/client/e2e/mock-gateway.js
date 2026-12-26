const http = require('http')

const HOST = process.env.MOCK_GATEWAY_HOST || '0.0.0.0'
const PORT = Number(process.env.MOCK_GATEWAY_PORT || 10081)

const server = http.createServer((req, res) => {
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.setHeader('Access-Control-Allow-Origin', '*')
  res.setHeader('Access-Control-Allow-Headers', '*')
  res.setHeader('Access-Control-Allow-Methods', 'GET,POST,PUT,DELETE,OPTIONS')

  if (req.method === 'OPTIONS') {
    res.writeHead(200)
    res.end()
    return
  }

  req.resume()

  let data = []
  const url = req.url || ''
  if (/stats|summary|current|detail|info|profile|config/.test(url)) data = {}

  res.writeHead(200)
  res.end(JSON.stringify({ code: '0000', message: 'success', data }))
})

server.listen(PORT, HOST, () => {
  console.log(`mock gateway listening on http://${HOST}:${PORT}`)
})
