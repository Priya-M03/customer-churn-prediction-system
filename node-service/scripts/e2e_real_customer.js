const fs = require('fs');
const path = require('path');
const axios = require('axios');
const app = require('../src/index');
const request = require('supertest');

// Read a real customer from data/processed/validation.csv
const csv = fs.readFileSync(path.resolve(__dirname, '..', '..', 'data', 'processed', 'validation.csv'), 'utf8');
const lines = csv.trim().split('\n');
const header = lines[0].split(',');
const row = lines[1].split(',');
const obj = {};
for (let i = 0; i < header.length; i++) {
  obj[header[i]] = row[i] === '' ? null : (isNaN(row[i]) ? row[i] : Number(row[i]));
}

const customerId = obj.customer_id;
// Build features object according to feature_metadata.json
const meta = JSON.parse(fs.readFileSync(path.resolve(__dirname, '..', 'config', 'feature_metadata.json')));
const features = {};
for (const k of meta.raw_input_columns_required) {
  features[k] = obj[k];
}

async function run() {
  console.log('Customer used:', customerId);

  // 1. POST to Node /api/predictions
  const payload = { customer_id: customerId, features };
  const nodeUrl = 'http://localhost:3000';
  const fastApiUrl = 'http://localhost:8000';

  try {
    const nodeResp = await axios.post(`${nodeUrl}/api/predictions`, payload, { timeout: 20000 });
    console.log('\nNode response:');
    console.log(JSON.stringify(nodeResp.data, null, 2));

    // 2. Direct call to FastAPI for comparison
    const fastResp = await axios.post(`${fastApiUrl}/predict`, payload, { timeout: 20000 });
    console.log('\nFastAPI response:');
    console.log(JSON.stringify(fastResp.data, null, 2));

    // 3. Retrieve customer from Node
    const cust = await axios.get(`${nodeUrl}/api/customers/${customerId}`);
    console.log('\nMongoDB stored customer:');
    console.log(JSON.stringify(cust.data, null, 2));

    // 4. Retrieve predictions list
    const preds = await axios.get(`${nodeUrl}/api/customers/${customerId}/predictions`);
    console.log('\nMongoDB prediction history:');
    console.log(JSON.stringify(preds.data, null, 2));

    const firstPred = preds.data[0];
    if (!firstPred) {
      console.error('No prediction found in DB for customer');
      process.exit(2);
    }

    // 5. Retrieve individual prediction by id
    const predId = firstPred._id || firstPred.id || firstPred._id?.$oid;
    const predDetail = await axios.get(`${nodeUrl}/api/predictions/${predId}`);
    console.log('\nMongoDB retrieved prediction:');
    console.log(JSON.stringify(predDetail.data, null, 2));

    // Comparison checks
    const fields = ['raw_probability','calibrated_probability','threshold','prediction','risk_level','model_version','explanation'];
    let allMatch = true;
    for (const f of fields) {
      const fast = JSON.stringify(fastResp.data[f]);
      const node = JSON.stringify(nodeResp.data[f]);
      const db = JSON.stringify(predDetail.data[f]);
      const ok = fast === node && node === db;
      console.log(`Field ${f}: fast==node==db? ${ok}`);
      if (!ok) allMatch = false;
    }

    // Check SHAP arrays
    const shapChecks = ['top_positive_factors','top_negative_factors'];
    for (const s of shapChecks) {
      const fastS = fastResp.data.explanation?.[s] || [];
      const nodeS = nodeResp.data.explanation?.[s] || [];
      const dbS = predDetail.data.explanation?.[s] || [];
      console.log(`SHAP ${s}: lengths fast/node/db = ${fastS.length}/${nodeS.length}/${dbS.length}`);
      if (JSON.stringify(fastS) !== JSON.stringify(nodeS) || JSON.stringify(nodeS) !== JSON.stringify(dbS)) allMatch = false;
    }

    console.log('\nFINAL MATCH:', allMatch);
    process.exit(allMatch ? 0 : 3);
  } catch (e) {
    console.error('ERROR', e.message);
    if (e.response) console.error('Response data:', e.response.data);
    process.exit(1);
  }
}

run();
