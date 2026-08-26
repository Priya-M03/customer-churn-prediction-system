const dotenv = require('dotenv');
const path = require('path');

dotenv.config({ path: path.resolve(process.cwd(), '.env') });

const FASTAPI_URL = process.env.FASTAPI_URL || 'http://localhost:8000';
const TIMEOUT_MS = parseInt(process.env.TIMEOUT_MS || '5000', 10);
const PORT = parseInt(process.env.PORT || '3000', 10);
const MONGODB_URI = process.env.MONGODB_URI || 'mongodb://localhost:27017';
const MONGODB_DATABASE = process.env.MONGODB_DATABASE || 'customer_churn';

module.exports = { FASTAPI_URL, TIMEOUT_MS, PORT, MONGODB_URI, MONGODB_DATABASE };
