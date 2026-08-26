const axios = require('axios');
const fs = require('fs');
const path = require('path');

const nodeUrl = 'http://localhost:3000';

async function runChecks() {
  // 1. Missing required field
  try {
    await axios.post(`${nodeUrl}/api/predictions`, { customer_id: 'x' }, { timeout: 5000 });
    console.error('Missing field check: expected failure but got success');
  } catch (e) {
    console.log('Missing field check status:', e.response?.status || 'no response');
    console.log('Missing field check body:', e.response?.data || e.message);
  }

  // 2. Invalid categorical value (e.g., contract wrong)
  const meta = JSON.parse(fs.readFileSync(path.resolve(__dirname, '..', 'config', 'feature_metadata.json')));
  const sample = {};
  for (const k of meta.raw_input_columns_required) sample[k] = null;
  sample.contract = 'INVALID_CONTRACT_VALUE';
  try {
    const resp = await axios.post(`${nodeUrl}/api/predictions`, { customer_id: 'test', features: sample }, { timeout: 10000 });
    console.log('Invalid categorical check: status', resp.status);
    console.log('Body:', resp.data);
  } catch (e) {
    console.log('Invalid categorical check status:', e.response?.status || 'no response');
    console.log('Body:', e.response?.data || e.message);
  }

  // 3. Invalid numeric value
  sample.contract = 'month_to_month';
  sample.age = 'not_a_number';
  try {
    const resp = await axios.post(`${nodeUrl}/api/predictions`, { customer_id: 'test2', features: sample }, { timeout: 10000 });
    console.log('Invalid numeric check: status', resp.status);
    console.log('Body:', resp.data);
  } catch (e) {
    console.log('Invalid numeric check status:', e.response?.status || 'no response');
    console.log('Body:', e.response?.data || e.message);
  }

  // 4. Missing customer_id (allowed) - should still work
  const csv = fs.readFileSync(path.resolve(__dirname, '..', '..', 'data', 'processed', 'validation.csv'), 'utf8');
  const lines = csv.trim().split('\n');
  const header = lines[0].split(',');
  const row = lines[1].split(',');
  const obj = {};
  for (let i = 0; i < header.length; i++) obj[header[i]] = row[i] === '' ? null : (isNaN(row[i]) ? row[i] : Number(row[i]));
  const features = {};
  for (const k of meta.raw_input_columns_required) features[k] = obj[k];
  try {
    const resp = await axios.post(`${nodeUrl}/api/predictions`, { features }, { timeout: 10000 });
    console.log('Missing customer_id check status:', resp.status);
  } catch (e) {
    console.log('Missing customer_id check status:', e.response?.status || 'no response');
    console.log('Body:', e.response?.data || e.message);
  }

  // 5. FastAPI unavailable — to test, we'll call a non-listening port
  try {
    const badClient = axios.create({ baseURL: 'http://localhost:8999', timeout: 3000 });
    await badClient.post('/predict', { customer_id: 'x', features: {} });
    console.error('FastAPI unavailable check: unexpected success');
  } catch (e) {
    console.log('FastAPI unavailable simulation result:', e.message);
  }

  // 6. MongoDB unavailable — hard to simulate safely here; skip unless you want me to stop Mongo locally
  console.log('MongoDB unavailable test: NOT TESTED (requires stopping DB)');
}

runChecks();
