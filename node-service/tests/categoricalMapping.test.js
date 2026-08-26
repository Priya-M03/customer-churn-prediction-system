// Regression test for gender/education/maritalStatus feature mapping.
//
// predictionController.js maps the frontend's compact request shape into the
// raw feature names FastAPI/LightGBM expect (see
// ml-service/model/feature_metadata.json). gender, education and
// maritalStatus were previously dropped entirely — this test exercises the
// real controller code (not a reimplementation) and asserts on the exact
// payload it hands to the ML client, for two distinct values of each field.

jest.mock('../src/mlClient');
jest.mock('../src/db/mongo', () => ({
  connect: jest.fn().mockResolvedValue({}),
  getDb: jest.fn(),
}));
jest.mock('../src/models/customerModel', () => ({ upsertCustomer: jest.fn().mockResolvedValue({}) }));
jest.mock('../src/models/predictionModel', () => ({ insertPrediction: jest.fn().mockResolvedValue({}) }));

const { predict } = require('../src/mlClient');
const { handlePredict } = require('../src/controllers/predictionController');

const CANNED_ML_RESPONSE = {
  customer_id: null,
  raw_probability: 0.5,
  calibrated_probability: 0.2,
  threshold: 0.081,
  prediction: 0,
  risk_level: 'LOW',
  model_version: 'test',
  explanation: { top_positive_factors: [], top_negative_factors: [] },
};

function mockReqRes(features) {
  predict.mockResolvedValue(CANNED_ML_RESPONSE);
  const req = { body: { customer_id: 'MAPPING_TEST', features } };
  const res = { status: jest.fn().mockReturnThis(), json: jest.fn() };
  return { req, res };
}

const BASE_FEATURES = {
  age: 35, tenureMonths: 12, contract: 'Month-to-month', paymentMethod: 'Credit Card',
  internetService: 'Fiber', techSupport: 'No', onlineSecurity: 'No', monthlyCharges: 69.9,
  latePayments: 0, satisfaction: 3, serviceCalls: 1, daysSinceLastInteraction: 5,
};

describe('predictionController gender/education/maritalStatus mapping', () => {
  beforeEach(() => predict.mockClear());

  test.each([
    ['Female', 'Female'],
    ['Male', 'Male'],
    ['Other', 'Other'],
  ])('gender "%s" is forwarded as raw feature "%s" unchanged', async (input, expected) => {
    const { req, res } = mockReqRes({ ...BASE_FEATURES, gender: input, education: "Bachelor's", maritalStatus: 'Single' });
    await handlePredict(req, res);
    const sentFeatures = predict.mock.calls[0][0].features;
    expect(sentFeatures.gender).toBe(expected);
  });

  test.each([
    ["Bachelor's", 'bachelor'],
    ["Master's", 'master'],
    ['PhD', 'phd'],
    ['High School', 'high_school'],
  ])('education "%s" maps to canonical raw value "%s"', async (input, expected) => {
    const { req, res } = mockReqRes({ ...BASE_FEATURES, gender: 'Male', education: input, maritalStatus: 'Single' });
    await handlePredict(req, res);
    const sentFeatures = predict.mock.calls[0][0].features;
    expect(sentFeatures.education).toBe(expected);
  });

  test('education with no canonical match (e.g. "Diploma") is passed through unchanged rather than invented', async () => {
    const { req, res } = mockReqRes({ ...BASE_FEATURES, gender: 'Male', education: 'Diploma', maritalStatus: 'Single' });
    await handlePredict(req, res);
    const sentFeatures = predict.mock.calls[0][0].features;
    expect(sentFeatures.education).toBe('Diploma');
  });

  test.each([
    ['Single', 'single'],
    ['Married', 'married'],
    ['Divorced', 'divorced'],
  ])('maritalStatus "%s" maps to canonical raw value "%s"', async (input, expected) => {
    const { req, res } = mockReqRes({ ...BASE_FEATURES, gender: 'Male', education: "Bachelor's", maritalStatus: input });
    await handlePredict(req, res);
    const sentFeatures = predict.mock.calls[0][0].features;
    expect(sentFeatures.marital_status).toBe(expected);
  });

  test('changing gender/education/maritalStatus changes the payload sent to the ML client', async () => {
    const { req: reqA, res: resA } = mockReqRes({ ...BASE_FEATURES, gender: 'Female', education: 'PhD', maritalStatus: 'Married' });
    await handlePredict(reqA, resA);
    const featuresA = predict.mock.calls[0][0].features;

    predict.mockClear();
    const { req: reqB, res: resB } = mockReqRes({ ...BASE_FEATURES, gender: 'Male', education: 'High School', maritalStatus: 'Divorced' });
    await handlePredict(reqB, resB);
    const featuresB = predict.mock.calls[0][0].features;

    expect(featuresA.gender).not.toBe(featuresB.gender);
    expect(featuresA.education).not.toBe(featuresB.education);
    expect(featuresA.marital_status).not.toBe(featuresB.marital_status);
  });
});
