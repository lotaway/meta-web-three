const rejectUnsupported = () => Promise.reject(new Error('Native Appsdk is unavailable on web'))

const Appsdk = {
  createNonce: rejectUnsupported,
  systemTimestampMs: rejectUnsupported,
  computeOrderTotal: rejectUnsupported,
  generateRequestSignature: rejectUnsupported,
}

export default Appsdk
