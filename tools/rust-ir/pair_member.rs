//! Specialize immutable pair-membership probes against an existing invariant memo.
//! Only the first LOAD_LOCAL changes. All original jump targets remain valid.
const LOCAL: i64 = 41;
const TUPLE: i64 = 42;
const MEMO_BEGIN: i64 = 81;
const MEMO_END: i64 = 82;
const APPLY: i64 = 6;
const MEMBER: i64 = 5;
const PAIR_PROBE: i64 = 83;

fn fits_slot(value: i64) -> bool {
    (0..64).contains(&value)
}

fn plan(p: &mut [i64]) -> usize {
    let mut count = 0;
    for i in (0..p.len().saturating_sub(7)).step_by(2) {
        if p[i] != LOCAL || p[i + 2] != LOCAL || p[i + 4..i + 7] != [TUPLE, 2, MEMO_BEGIN]
            || !fits_slot(p[i + 1]) || !fits_slot(p[i + 3])
        {
            continue;
        }
        let operand = p[i + 7] as u64;
        let end = (operand as u32) as usize;
        // Only unkeyed, reference-valued per-invariant memo hits are substitutable.
        if operand >> 49 != 0 || (operand >> 35) & 127 != 0 || end % 2 != 0
            || end < i + 10 || end + 6 > p.len() || p[end - 2] != MEMO_END
            || (p[end - 1] as u64 >> 32) != operand >> 32
            || p[end - 1] as u32 as usize != i + 6 || p[end] != LOCAL
            || !fits_slot(p[end + 1]) || p[end + 2] != APPLY || p[end + 4] != MEMBER
        {
            continue;
        }
        p[i] = PAIR_PROBE;
        count += 1;
    }
    count
}

/// # Safety
/// A non-null pointer must refer to `len` exclusively writable, initialized i64 words.
/// The caller supplies the device-upload copy of a single compiled expression.
#[no_mangle]
pub unsafe extern "C" fn tlc_plan_pair_members(words: *mut i64, len: usize) -> usize {
    if words.is_null() || len % 2 != 0 {
        return 0;
    }
    plan(unsafe { std::slice::from_raw_parts_mut(words, len) })
}

#[test]
fn respects_memo_shape_and_entry_points() {
    let code = [41, 1, 41, 2, 42, 2, 81, 14, 1, 0, 1, 0, 82, 6, 41, 3, 6, 0, 5, 0, 17, 0];
    let mut p = code;
    assert_eq!(plan(&mut p), 1);
    assert_eq!(&p[1..], &code[1..]);
    for (pc, value) in [(1, -1), (3, 65), (7, 13), (7, 9999), (7, 14 | 1 << 35),
            (7, 14 | 1 << 49), (7, 14 | 1 << 50), (12, 1), (13, 4), (16, 4), (18, 4)] {
        let mut p = code;
        p[pc] = value;
        assert_eq!(plan(&mut p), 0);
    }
}
