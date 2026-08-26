const axios = require('axios');
const { FASTAPI_URL, TIMEOUT_MS } = require('./config');

const client = axios.create({ baseURL: FASTAPI_URL, timeout: TIMEOUT_MS });

async function predict(payload) {
  // payload should be { customer_id, features }
  const resp = await client.post('/predict', payload);
  return resp.data;
}

module.exports = { predict };
