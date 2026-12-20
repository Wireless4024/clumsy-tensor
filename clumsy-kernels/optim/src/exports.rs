use crate::adamw;
use crate::arguments::AdamWArgs;

#[clumsy_compute::kernel(launch = adamw::plan, admit = adamw::admit)]
/// # Safety
/// Arguments satisfy adamw::map's complete pointer and coefficient contract.
pub unsafe fn clumsy_adamw_f32(args: AdamWArgs) {
    adamw::map(&args);
}
