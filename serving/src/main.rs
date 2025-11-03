use actix_web::{post, web, App, HttpResponse, HttpServer, Responder};
use ndarray::{Array2, Array3, Axis};
use onnxruntime::{environment::Environment, session::SessionBuilder, ndarray_tensor::NdArrayTensor};
use once_cell::sync::Lazy;
use serde::Deserialize;

static ENV: Lazy<Environment> = Lazy::new(|| Environment::builder().with_name("hybrid").build().unwrap());

#[derive(Deserialize)]
struct PredictRequest {
	X_seq: Vec<Vec<Vec<f32>>>,
	X_static: Vec<Vec<f32>>,
	weight_lstm: Option<f32>,
	weight_xgb: Option<f32>,
	sensitivity: Option<f32>,
}

fn combine_probs(lstm: &Array1<f32>, tree: &Array1<f32>, wl: f32, wx: f32, sens: f32) -> Vec<f32> {
	use ndarray::Array1;
	let clip = |p: f32| p.max(1e-6).min(1.0 - 1e-6);
	let bias = (0.5 - sens) * 1.5;
	let mut out = Vec::with_capacity(lstm.len());
	for i in 0..lstm.len() {
		let ll = (clip(lstm[i]) / (1.0 - clip(lstm[i]))).ln();
		let lt = (clip(tree[i]) / (1.0 - clip(tree[i]))).ln();
		let lc = wl * ll + wx * lt + bias;
		out.push(1.0 / (1.0 + (-lc).exp()));
	}
	out
}

#[post("/predict")]
async fn predict(body: web::Json<PredictRequest>) -> impl Responder {
	let wl = body.weight_lstm.unwrap_or(0.55);
	let wx = body.weight_xgb.unwrap_or(0.45);
	let sens = body.sensitivity.unwrap_or(0.5);

	let n = body.X_seq.len();
	let t = body.X_seq[0].len();
	let f = body.X_seq[0][0].len();
	let mut seq = Array3::<f32>::zeros((n, t, f));
	for i in 0..n { for j in 0..t { for k in 0..f { seq[(i,j,k)] = body.X_seq[i][j][k]; } } }

	let mut static_f = Array2::<f32>::zeros((n, body.X_static[0].len()));
	for i in 0..n { for j in 0..body.X_static[0].len() { static_f[(i,j)] = body.X_static[i][j]; } }

	// Aggregate basic stats to match training feature concat
	let mean = seq.mean_axis(Axis(1)).unwrap();
	let std = seq.std_axis(Axis(1), 0.0);
	let min = seq.map_axis(Axis(1), |v| v.iter().cloned().fold(f32::INFINITY, f32::min));
	let max = seq.map_axis(Axis(1), |v| v.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
	let x_agg = ndarray::concatenate![Axis(1), mean, std, min, max];
	let x_tree = ndarray::concatenate![Axis(1), x_agg, static_f];

	// Load sessions (for demo simplicity load each request; in prod use Lazy static)
	let seq_sess = SessionBuilder::new(&ENV).unwrap().with_model_from_file("artifacts/sequence_model.onnx").unwrap();
	let tree_sess = SessionBuilder::new(&ENV).unwrap().with_model_from_file("artifacts/tree_model.onnx").unwrap();

	let seq_in = NdArrayTensor::from_array(seq.view());
	let seq_out = seq_sess.run(vec![seq_in]).unwrap();
	let seq_prob: Array2<f32> = seq_out[0].try_extract().unwrap();
	let seq_prob = seq_prob.column(0).to_owned();

	let tree_in = NdArrayTensor::from_array(x_tree.view());
	let tree_out = tree_sess.run(vec![tree_in]).unwrap();
	let tree_prob: Array2<f32> = tree_out[0].try_extract().unwrap();
	let tree_prob = tree_prob.column(1).to_owned_or(tree_prob.column(0).to_owned());

	let combined = combine_probs(&seq_prob, &tree_prob, wl, wx, sens);
	let risk: Vec<f32> = combined.iter().map(|p| p * 100.0).collect();
	HttpResponse::Ok().json(serde_json::json!({ "prob": combined, "risk": risk }))
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
	HttpServer::new(|| App::new().service(predict))
		.bind(("127.0.0.1", 8080))?
		.run()
		.await
}



