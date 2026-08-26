const { MongoClient } = require('mongodb');
const { MONGODB_URI, MONGODB_DATABASE } = require('../config');

let client;
let db;

async function connect() {
  if (db) return db;
  client = new MongoClient(MONGODB_URI, { useNewUrlParser: true, useUnifiedTopology: true });
  await client.connect();
  db = client.db(MONGODB_DATABASE);
  // Ensure indexes
  await db.collection('customers').createIndex({ customer_id: 1 }, { unique: true });
  await db.collection('predictions').createIndex({ customer_id: 1 });
  await db.collection('predictions').createIndex({ created_at: -1 });
  return db;
}

function getDb() {
  if (!db) throw new Error('MongoDB not connected');
  return db;
}

async function close() {
  if (client) await client.close();
  client = null;
  db = null;
}

// Ensure connections are closed on process exit to avoid open handles (helps Jest exit)
process.on('beforeExit', async () => {
  try { await close(); } catch (e) { /* ignore */ }
});
process.on('SIGINT', async () => {
  try { await close(); } catch (e) { /* ignore */ }
  process.exit(0);
});

module.exports = { connect, getDb, close };
