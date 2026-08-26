const axios = require('axios');
const fs = require('fs');
const path = require('path');

const nodeUrl = 'http://localhost:3000';
const fastUrl = 'http://localhost:8000';

function loadFeatures() {
  const csv = fs.readFileSync(path.resolve(__dirname, '..', '..', 'data', 'processed', 'validation.csv'), 'utf8');
  const lines = csv.trim().split('\n');
  const header = lines[0].split(',');
  const row = lines[1].split(',');
  const obj = {};
  for (let i = 0; i < header.length; i++) obj[header[i]] = row[i] === '' ? null : (isNaN(row[i]) ? row[i] : Number(row[i]));
  const meta = JSON.parse(fs.readFileSync(path.resolve(__dirname, '..', 'config', 'feature_metadata.json')));
  const features = {};
  for (const k of meta.raw_input_columns_required) features[k] = obj[k];
  return features;
}

async function run() {
  const features = loadFeatures();
  console.log('Features payload prepared.');

  try {
    const nodeResp = await axios.post(`${nodeUrl}/api/predictions`, { features }, { timeout: 10000 });
    console.log('Node status:', nodeResp.status);
    console.log('Node body:', JSON.stringify(nodeResp.data, null, 2));
  } catch (e) {
    console.error('Node error status:', e.response?.status || e.code || 'no response');
    console.error('Node body:', e.response?.data || e.message);
  }

  try {
    const fastResp = await axios.post(`${fastUrl}/predict`, { features }, { timeout: 10000 });
    console.log('FastAPI status:', fastResp.status);
    console.log('FastAPI body:', JSON.stringify(fastResp.data, null, 2));
  } catch (e) {
    console.error('FastAPI error status:', e.response?.status || e.code || 'no response');
    console.error('FastAPI body:', JSON.stringify(e.response?.data || e.message, null, 2));
  }
}

run();
