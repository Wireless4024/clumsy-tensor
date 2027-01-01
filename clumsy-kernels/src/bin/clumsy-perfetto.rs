//! Convert one raw trace or a directory of gang member files without loading a device.
use clumsy_kernels::profiling::perfetto::Recording;
use std::{
    env,
    io,
    path::PathBuf,
};

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let (Some(input), Some(output), None) = (args.next(), args.next(), args.next()) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: clumsy-perfetto <trace.jsonl | gang-directory> <new.pftrace>",
        ));
    };
    Recording::read(input)?.write_file(output)
}
