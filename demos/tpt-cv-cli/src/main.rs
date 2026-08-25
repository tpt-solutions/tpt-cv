// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-cli` — a small command-line front-end over the `tpt-cv` library.
//!
//! Usage:
//! ```text
//! tpt-cv-cli blur    <input> <output> [--sigma F] [--radius N]
//! tpt-cv-cli edges   <input> <output> [--low F] [--high F] [--sigma F]
//! tpt-cv-cli morph   <erode|dilate|open|close> <input> <output> [--kernel cross|square]
//! tpt-cv-cli features <input> <output> [--fast T] [--max N]
//! tpt-cv-cli warp    <input> <output> --quad "x0,y0 x1,y1 x2,y2 x3,y3" --out WxH
//! tpt-cv-cli infer   <model.onnx> <input>
//! ```
//!
//! Every subcommand reads a PNG/JPEG, runs the corresponding `tpt-cv` pipeline,
//! and writes a PNG/JPEG (except `infer`, which prints the output tensor to
//! stdout). Channel layouts are interleaved RGB; edge/morphology/feature steps
//! run on a derived grayscale image and are written back as RGB.

use std::collections::HashMap;

use tpt_cv_core::color;
use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_dnn::bridge;
use tpt_cv_dnn::Session;
use tpt_cv_feature::orb_detect_and_compute;
use tpt_cv_filter::conv::{gaussian_blur, Border};
use tpt_cv_filter::edge::canny;
use tpt_cv_filter::morphology::{close, dilate, erode, open, Kernel};
use tpt_cv_geo::warp::{homography_rect_to_quad, warp_perspective};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(e) = run(&args[1..]) {
        eprintln!("tpt-cv-cli: {e}");
        std::process::exit(1);
    }
}

struct Args {
    positionals: Vec<String>,
    flags: HashMap<String, String>,
}

fn parse_args(args: &[String]) -> Args {
    let mut positionals = Vec::new();
    let mut flags = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(key) = a.strip_prefix("--") {
            let val = if i + 1 < args.len() {
                args[i + 1].clone()
            } else {
                String::new()
            };
            flags.insert(key.to_string(), val);
            i += 2;
        } else {
            positionals.push(a.clone());
            i += 1;
        }
    }
    Args { positionals, flags }
}

fn get_flag(args: &Args, key: &str, default: &str) -> String {
    args.flags
        .get(key)
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn run(args: &[String]) -> Result<(), String> {
    let parsed = parse_args(args);
    let Some(sub) = parsed.positionals.first().cloned() else {
        return Err(usage());
    };
    match sub.as_str() {
        "blur" => cmd_blur(&parsed),
        "edges" => cmd_edges(&parsed),
        "morph" => cmd_morph(&parsed),
        "features" => cmd_features(&parsed),
        "warp" => cmd_warp(&parsed),
        "infer" => cmd_infer(&parsed),
        other => Err(format!("unknown subcommand `{other}`\n{}", usage())),
    }
}

fn usage() -> String {
    "usage:\n  \
     tpt-cv-cli blur <input> <output> [--sigma F] [--radius N]\n  \
     tpt-cv-cli edges <input> <output> [--low F] [--high F] [--sigma F]\n  \
     tpt-cv-cli morph <erode|dilate|open|close> <input> <output> [--kernel cross|square]\n  \
     tpt-cv-cli features <input> <output> [--fast T] [--max N]\n  \
     tpt-cv-cli warp <input> <output> --quad \"x0,y0 x1,y1 x2,y2 x3,y3\" --out WxH\n  \
     tpt-cv-cli infer <model.onnx> <input>"
        .to_string()
}

// ---------------------------------------------------------------------------
// Image I/O (interleaved RGB)
// ---------------------------------------------------------------------------

fn load_rgb(path: &str) -> Result<(usize, usize, Vec<u8>), String> {
    let img = image::open(path)
        .map_err(|e| format!("failed to open `{path}`: {e}"))?
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok((w, h, img.into_raw()))
}

fn save_rgb(path: &str, w: usize, h: usize, data: &[u8]) -> Result<(), String> {
    let img = image::RgbImage::from_raw(w as u32, h as u32, data.to_vec())
        .ok_or_else(|| format!("invalid image dimensions for `{path}`"))?;
    img.save(path)
        .map_err(|e| format!("failed to save `{path}`: {e}"))
}

fn buf_from_rgb(w: usize, h: usize, data: &[u8]) -> Result<ImageBuf<u8, 3>, String> {
    let mut b = ImageBuf::<u8, 3>::new(w, h);
    {
        let mut img = b.as_image_mut();
        let slice = img
            .as_contiguous_slice_mut()
            .ok_or_else(|| "image buffer is not contiguous".to_string())?;
        if slice.len() != data.len() {
            return Err(format!(
                "pixel data length {} does not match {}x{}x3 buffer",
                data.len(),
                w,
                h
            ));
        }
        slice.copy_from_slice(data);
    }
    Ok(b)
}

fn rgb_to_gray(buf: &ImageBuf<u8, 3>) -> ImageBuf<u8, 1> {
    let (w, h) = (buf.as_image().width(), buf.as_image().height());
    let mut gray = ImageBuf::<u8, 1>::new(w, h);
    color::rgb_to_gray(&buf.as_image(), &mut gray.as_image_mut());
    gray
}

fn gray_to_rgb(buf: &ImageBuf<u8, 1>) -> ImageBuf<u8, 3> {
    let (w, h) = (buf.as_image().width(), buf.as_image().height());
    let mut rgb = ImageBuf::<u8, 3>::new(w, h);
    color::gray_to_rgb(&buf.as_image(), &mut rgb.as_image_mut());
    rgb
}

// ---------------------------------------------------------------------------
// Subcommands
// ---------------------------------------------------------------------------

fn cmd_blur(args: &Args) -> Result<(), String> {
    let input = args.positionals.get(1).ok_or(usage())?;
    let output = args.positionals.get(2).ok_or(usage())?;
    let sigma: f32 = get_flag(args, "sigma", "1.0")
        .parse()
        .map_err(|_| "invalid --sigma".to_string())?;
    let radius: usize = get_flag(args, "radius", "3")
        .parse()
        .map_err(|_| "invalid --radius".to_string())?;

    let (w, h, data) = load_rgb(input)?;
    let src = buf_from_rgb(w, h, &data)?;
    let mut dst = ImageBuf::<u8, 3>::new(w, h);
    if !gaussian_blur(
        &src.as_image(),
        sigma,
        radius,
        &mut dst.as_image_mut(),
        Border::Replicate,
    ) {
        return Err("gaussian_blur failed".into());
    }
    save_rgb(
        output,
        w,
        h,
        dst.as_image()
            .as_contiguous_slice()
            .ok_or_else(|| format!("non-contiguous output buffer for `{output}`"))?,
    )?;
    println!("wrote {output} ({w}x{h}, gaussian sigma={sigma} radius={radius})");
    Ok(())
}

fn cmd_edges(args: &Args) -> Result<(), String> {
    let input = args.positionals.get(1).ok_or(usage())?;
    let output = args.positionals.get(2).ok_or(usage())?;
    let low: f32 = get_flag(args, "low", "50.0")
        .parse()
        .map_err(|_| "invalid --low".to_string())?;
    let high: f32 = get_flag(args, "high", "150.0")
        .parse()
        .map_err(|_| "invalid --high".to_string())?;
    let sigma: f32 = get_flag(args, "sigma", "1.0")
        .parse()
        .map_err(|_| "invalid --sigma".to_string())?;

    let (w, h, data) = load_rgb(input)?;
    let src = buf_from_rgb(w, h, &data)?;
    let gray = rgb_to_gray(&src);
    let mut edges = ImageBuf::<u8, 1>::new(w, h);
    if !canny(
        &gray.as_image(),
        low,
        high,
        sigma,
        &mut edges.as_image_mut(),
    ) {
        return Err("canny failed".into());
    }
    let out = gray_to_rgb(&edges);
    save_rgb(
        output,
        w,
        h,
        out.as_image()
            .as_contiguous_slice()
            .ok_or_else(|| format!("non-contiguous output buffer for `{output}`"))?,
    )?;
    println!("wrote {output} ({w}x{h}, Canny edges)");
    Ok(())
}

fn cmd_morph(args: &Args) -> Result<(), String> {
    let op = args.positionals.get(1).ok_or(usage())?.clone();
    let input = args.positionals.get(2).ok_or(usage())?;
    let output = args.positionals.get(3).ok_or(usage())?;
    let kernel = match get_flag(args, "kernel", "square").as_str() {
        "cross" => Kernel::Cross,
        "square" => Kernel::Square,
        other => return Err(format!("unknown --kernel `{other}`")),
    };

    let (w, h, data) = load_rgb(input)?;
    let src = buf_from_rgb(w, h, &data)?;
    let gray = rgb_to_gray(&src);
    let mut dst = ImageBuf::<u8, 1>::new(w, h);
    let mut scratch = ImageBuf::<u8, 1>::new(w, h);
    let ok = match op.as_str() {
        "erode" => erode(&gray.as_image(), kernel, &mut dst.as_image_mut()),
        "dilate" => dilate(&gray.as_image(), kernel, &mut dst.as_image_mut()),
        "open" => open(
            &gray.as_image(),
            kernel,
            &mut scratch.as_image_mut(),
            &mut dst.as_image_mut(),
        ),
        "close" => close(
            &gray.as_image(),
            kernel,
            &mut scratch.as_image_mut(),
            &mut dst.as_image_mut(),
        ),
        other => return Err(format!("unknown morph op `{other}`")),
    };
    if !ok {
        return Err(format!("morph `{op}` failed"));
    }
    let out = gray_to_rgb(&dst);
    save_rgb(
        output,
        w,
        h,
        out.as_image()
            .as_contiguous_slice()
            .ok_or_else(|| format!("non-contiguous output buffer for `{output}`"))?,
    )?;
    println!("wrote {output} ({w}x{h}, morphology {op})");
    Ok(())
}

fn cmd_features(args: &Args) -> Result<(), String> {
    let input = args.positionals.get(1).ok_or(usage())?;
    let output = args.positionals.get(2).ok_or(usage())?;
    let fast: u8 = get_flag(args, "fast", "10")
        .parse()
        .map_err(|_| "invalid --fast".to_string())?;
    let max_features: usize = get_flag(args, "max", "200")
        .parse()
        .map_err(|_| "invalid --max".to_string())?;

    let (w, h, data) = load_rgb(input)?;
    let src = buf_from_rgb(w, h, &data)?;
    let gray = rgb_to_gray(&src);
    let kpts = orb_detect_and_compute(&gray.as_image(), fast, max_features);
    let mut out = buf_from_rgb(w, h, &data)?;
    for k in &kpts {
        let (x, y) = (k.pt.x, k.pt.y);
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            out.as_image_mut()
                .set_pixel(x as usize, y as usize, Pixel::new([255, 0, 0]));
        }
    }
    save_rgb(
        output,
        w,
        h,
        out.as_image()
            .as_contiguous_slice()
            .ok_or_else(|| format!("non-contiguous output buffer for `{output}`"))?,
    )?;
    println!("wrote {output} ({w}x{h}, {} ORB keypoints)", kpts.len());
    Ok(())
}

fn cmd_warp(args: &Args) -> Result<(), String> {
    let input = args.positionals.get(1).ok_or(usage())?;
    let output = args.positionals.get(2).ok_or(usage())?;
    let quad_str = args.flags.get("quad").ok_or("missing --quad")?;
    let out_size = args.flags.get("out").ok_or("missing --out")?;

    let pts: Result<Vec<[f32; 2]>, String> = quad_str
        .split_whitespace()
        .map(|pair| {
            let (a, b) = pair
                .split_once(',')
                .ok_or_else(|| format!("bad point `{pair}` (expected x,y)"))?;
            let x: f32 = a.trim().parse().map_err(|_| format!("bad x in `{pair}`"))?;
            let y: f32 = b.trim().parse().map_err(|_| format!("bad y in `{pair}`"))?;
            Ok([x, y])
        })
        .collect();
    let pts = pts?;
    if pts.len() != 4 {
        return Err("--quad must specify exactly 4 points".into());
    }
    let quad: [[f32; 2]; 4] = [pts[0], pts[1], pts[2], pts[3]];

    let (ow, oh) = out_size
        .split_once('x')
        .ok_or_else(|| format!("bad --out `{out_size}` (expected WxH)"))?;
    let ow: usize = ow.parse().map_err(|_| "bad --out width".to_string())?;
    let oh: usize = oh.parse().map_err(|_| "bad --out height".to_string())?;

    let (w, h, data) = load_rgb(input)?;
    let src = buf_from_rgb(w, h, &data)?;
    let h_mat = homography_rect_to_quad(&quad, ow as f32, oh as f32)
        .ok_or("failed to estimate homography")?;
    let mut dst = ImageBuf::<u8, 3>::new(ow, oh);
    if !warp_perspective(&src.as_image(), &h_mat, &mut dst.as_image_mut()) {
        return Err("warp_perspective failed".into());
    }
    save_rgb(
        output,
        ow,
        oh,
        dst.as_image()
            .as_contiguous_slice()
            .ok_or_else(|| format!("non-contiguous output buffer for `{output}`"))?,
    )?;
    println!("wrote {output} ({ow}x{oh}, perspective warp)");
    Ok(())
}

fn cmd_infer(args: &Args) -> Result<(), String> {
    let model = args.positionals.get(1).ok_or(usage())?;
    let input = args.positionals.get(2).ok_or(usage())?;

    let session = Session::from_file(model).map_err(|e| format!("{e}"))?;
    println!(
        "loaded {} (ir_version={}, backend={})",
        model,
        session.ir_version(),
        session.backend_name()
    );
    let inputs = session.input_names();
    println!("inputs:  {:?}", inputs);
    println!("outputs: {:?}", session.output_names());

    let (w, h, data) = load_rgb(input)?;
    let src = buf_from_rgb(w, h, &data)?;
    let tensor = bridge::image_to_nchw(&src.as_image(), true);
    let input_name = inputs.first().ok_or("model declares no inputs")?.clone();
    let outputs = session
        .run(&[(input_name, tensor)])
        .map_err(|e| format!("{e}"))?;
    for (i, out) in outputs.iter().enumerate() {
        let d = out.data();
        let n = d.len().min(16);
        println!(
            "output[{i}] shape={:?} (showing first {n} of {}): {:?}",
            out.shape(),
            d.len(),
            &d[..n]
        );
    }
    Ok(())
}
