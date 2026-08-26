const request = require('supertest');
const app = require('../src/index');
const path = require('path');
const fs = require('fs');
const { close } = require('../src/db/mongo');

// This integration test requires the FastAPI service to be running at FASTAPI_URL (see .env.example)

// The MongoDB driver keeps a pooled connection open for reuse, which is
// exactly what you want in the running server but leaves Jest waiting on an
// open handle forever once the test file's request has connected it (see
// db/mongo.js connect()). Close it explicitly so `npm test` exits on its own
// instead of needing --forceExit.
afterAll(async () => {
  await close();
});

const sample = JSON.parse(fs.readFileSync(path.resolve(__dirname, '..', 'config', 'feature_metadata.json')));
const sampleFeatures = {};
for (const k of sample.raw_input_columns_required) {
  sampleFeatures[k] = null;
}

describe('Node -> FastAPI integration', () => {
  test('POST /api/predictions should forward to FastAPI and validate full prediction response when available', async () => {
    const payload = { customer_id: 'demo', features: sampleFeatures };
    const res = await request(app).post('/api/predictions').send(payload).timeout({ deadline: 20000 });

    // Distinguish FastAPI unavailable vs available
    if ([502, 504].includes(res.status)) {
      console.warn(`FastAPI appears unavailable (status=${res.status}). Integration test cannot perform prediction.`);
      return;
    }

    // At this point we require an actual 200 with a complete prediction response
    expect(res.status).toBe(200);
    // Print full response for inspection
    console.log('Full prediction response:\n', JSON.stringify(res.body, null, 2));

    const body = res.body;

    // Required top-level fields
    const requiredFields = ['raw_probability', 'calibrated_probability', 'threshold', 'prediction', 'risk_level', 'explanation', 'model_version'];
    for (const f of requiredFields) expect(body).toHaveProperty(f);

    // 2. raw_probability must exist and be a number
    expect(typeof body.raw_probability).toBe('number');
    // 3. calibrated_probability must exist and be a number or null
    expect(body.calibrated_probability === null || typeof body.calibrated_probability === 'number').toBe(true);
    // 4. threshold must exist and be a number
    expect(typeof body.threshold).toBe('number');
    // 5. prediction must be 0 or 1
    expect([0, 1]).toContain(body.prediction);
    // 6. risk_level must be one of LOW, MEDIUM, HIGH
    expect(['LOW', 'MEDIUM', 'HIGH']).toContain(body.risk_level);
    // 7. explanation must be an object
    expect(typeof body.explanation).toBe('object');
    // 8. model_version must be a string
    expect(typeof body.model_version).toBe('string');

    // 9. probabilities between 0 and 1
    expect(body.raw_probability).toBeGreaterThanOrEqual(0);
    expect(body.raw_probability).toBeLessThanOrEqual(1);
    if (body.calibrated_probability !== null) {
      expect(body.calibrated_probability).toBeGreaterThanOrEqual(0);
      expect(body.calibrated_probability).toBeLessThanOrEqual(1);
    }

    // 10. threshold between 0 and 1
    expect(body.threshold).toBeGreaterThanOrEqual(0);
    expect(body.threshold).toBeLessThanOrEqual(1);

    // 11. prediction consistency with FastAPI logic (uses calibrated if present else raw)
    const prob_for_decision = body.calibrated_probability !== null ? body.calibrated_probability : body.raw_probability;
    const expectedPrediction = prob_for_decision >= body.threshold ? 1 : 0;
    expect(body.prediction).toBe(expectedPrediction);

    // 12. Verify explanation SHAP structure: top_positive_factors & top_negative_factors arrays
    expect(body.explanation).toHaveProperty('top_positive_factors');
    expect(body.explanation).toHaveProperty('top_negative_factors');
    expect(Array.isArray(body.explanation.top_positive_factors)).toBe(true);
    expect(Array.isArray(body.explanation.top_negative_factors)).toBe(true);
    // If there are any factors, verify expected keys
    const sampleFactor = body.explanation.top_positive_factors[0] || body.explanation.top_negative_factors[0];
    if (sampleFactor) {
      expect(sampleFactor).toHaveProperty('feature');
      expect(sampleFactor).toHaveProperty('value');
      expect(sampleFactor).toHaveProperty('shap_value');
      expect(sampleFactor).toHaveProperty('direction');
    }
  });
});
