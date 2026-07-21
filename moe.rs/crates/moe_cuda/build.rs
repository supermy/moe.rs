// build.rs — 编译 cuda/*.cu 为静态库，供 moe_cuda 链接。
//
// 目标 GPU: RTX 5060 Ti (sm_120, Blackwell), CUDA 13.3。
// 如果 nvcc 不可用或 CUDA_DISABLED=1，跳过编译（纯 CPU 构建）。

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(cpu_only)");
    let cuda_disabled = std::env::var("CUDA_DISABLED").unwrap_or_default() == "1";
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("cannot find workspace root");
    let cuda_dir = workspace_root.join("cuda");

    // 收集 .cu 源文件
    let mut sources: Vec<PathBuf> = Vec::new();
    if cuda_dir.exists() {
        for entry in std::fs::read_dir(&cuda_dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("cu") {
                sources.push(path);
            }
        }
    }

    if cuda_disabled || sources.is_empty() {
        println!("cargo:warning=CUDA kernels skipped (cuda_disabled={cuda_disabled}, sources={})", sources.len());
        println!("cargo:rustc-cfg=cpu_only");
        return;
    }

    // 检测 nvcc
    let nvcc = which_nvcc();
    let nvcc = match nvcc {
        Some(p) => p,
        None => {
            println!("cargo:warning=nvcc not found, building CPU-only");
            println!("cargo:rustc-cfg=cpu_only");
            return;
        }
    };

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let lib_path = out_dir.join("libmoe_cuda.a");

    // 逐个编译 .cu -> .o，再打包为静态库
    let mut objects: Vec<PathBuf> = Vec::new();
    for src in &sources {
        let obj = out_dir.join(format!(
            "{}.o",
            src.file_stem().unwrap().to_str().unwrap()
        ));
        let output = Command::new(&nvcc)
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(&obj)
            .arg("-O3")
            .arg("-std=c++17")
            .arg("-arch=sm_120")
            .arg("--use_fast_math")
            .arg("-Xcompiler")
            .arg("-fPIC")
            .arg("-I")
            .arg(cuda_dir.join("include"))
            .output();
        match output {
            Ok(out) if out.status.success() => objects.push(obj),
            other => {
                println!("cargo:warning=Failed to compile {}, falling back to CPU-only", src.display());
                if let Ok(out) = other {
                    println!("cargo:warning=nvcc status={:?}", out.status);
                    println!("cargo:warning=nvcc stdout: {}", String::from_utf8_lossy(&out.stdout));
                    println!("cargo:warning=nvcc stderr: {}", String::from_utf8_lossy(&out.stderr));
                }
                println!("cargo:rustc-cfg=cpu_only");
                return;
            }
        }
    }

    // 打包静态库
    let ar = std::env::var("AR").unwrap_or_else(|_| "ar".into());
    let _ = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_path)
        .args(&objects)
        .status();

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=moe_cuda");
    // CUDA 运行时库搜索路径
    for lib_dir in &[
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-13.3/lib64",
        "/usr/local/cuda-13.0/lib64",
        "/usr/local/cuda-13.3/targets/x86_64-linux/lib",
        "/usr/local/cuda-13.0/targets/x86_64-linux/lib",
    ] {
        if std::path::Path::new(lib_dir).exists() {
            println!("cargo:rustc-link-search=native={}", lib_dir);
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    // 显式跟踪每个 .cu 源文件 (目录级 rerun-if-changed 不检测文件 mtime 变化)
    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
    }
    println!("cargo:rerun-if-changed={}", cuda_dir.join("include/moe_cuda.h").display());
}

fn which_nvcc() -> Option<PathBuf> {
    // 优先使用环境变量
    if let Ok(p) = std::env::var("NVCC") {
        return Some(PathBuf::from(p));
    }
    // 尝试 PATH 中的 nvcc
    if Command::new("nvcc").arg("--version").output().is_ok() {
        return Some(PathBuf::from("nvcc"));
    }
    // 常见安装路径
    for prefix in &["/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"] {
        let p = PathBuf::from(prefix);
        if p.exists() {
            return Some(p);
        }
    }
    None
}
