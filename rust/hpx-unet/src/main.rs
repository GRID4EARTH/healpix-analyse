//! hpx-unet: standalone GPU trainer of the HEALPix U-Nets of healpix-analyse.
//!
//! ```text
//! hpx-unet train  config.json     train, write the results JSON (+ test predictions)
//! hpx-unet verify case.json ...   compare forward / gradients / Adam step with a PyTorch dump
//! hpx-unet info                   GPU and cuBLAS found
//! ```

#![allow(dead_code)] // small helpers of the library-like modules

mod config;
mod cublas;
mod geometry;
mod hgnn;
mod gpu;
mod model;
mod nn;
mod npy;
mod train;
mod verify;

use std::path::Path;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage: hpx-unet train <config.json> | verify <case.json>... | info");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return usage();
    }
    match args[1].as_str() {
        "train" if args.len() == 3 => match config::Config::load(Path::new(&args[2])).and_then(|c| train::run(&c)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "verify" if args.len() >= 3 => {
            let mut all = true;
            for a in &args[2..] {
                match verify::run(Path::new(a)) {
                    Ok(ok) => all &= ok,
                    Err(e) => {
                        eprintln!("error: {a}: {e}");
                        all = false;
                    }
                }
            }
            println!("{}", if all { "ALL PASSED" } else { "SOME CHECKS FAILED" });
            if all {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        "info" => match gpu::Gpu::new(0) {
            Ok(g) => {
                println!("GPU {} ({} SMs), kernels compiled, cuBLAS loaded", g.name, g.sm_count);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        _ => usage(),
    }
}
