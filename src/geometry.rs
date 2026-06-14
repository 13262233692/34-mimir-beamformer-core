use std::f64::consts::PI;

const SPEED_OF_LIGHT: f64 = 299_792_458.0;
const EARTH_ROTATION_RATE: f64 = 7.292_115_9e-5;
const SECONDS_PER_SIDEREAL_DAY: f64 = 86_164.090_5;

#[derive(Debug, Clone, Copy)]
pub struct EquatorialCoords {
    pub ra: f64,
    pub dec: f64,
}

impl EquatorialCoords {
    pub fn new(ra_hours: f64, dec_degrees: f64) -> Self {
        EquatorialCoords {
            ra: ra_hours.to_radians() * 15.0,
            dec: dec_degrees.to_radians(),
        }
    }

    pub fn ra_rad(&self) -> f64 {
        self.ra
    }

    pub fn dec_rad(&self) -> f64 {
        self.dec
    }

    pub fn direction_vector(&self) -> [f64; 3] {
        let s = self.dec.sin();
        let c = self.dec.cos();
        [
            c * self.ra.cos(),
            c * self.ra.sin(),
            s,
        ]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ItrfPosition {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl ItrfPosition {
    pub fn new(x_meters: f64, y_meters: f64, z_meters: f64) -> Self {
        ItrfPosition {
            x: x_meters,
            y: y_meters,
            z: z_meters,
        }
    }

    pub fn from_geodetic(lat_deg: f64, lon_deg: f64, alt_m: f64) -> Self {
        let a = 6_378_137.0_f64;
        let f = 1.0 / 298.257_223_563;
        let e2 = 2.0 * f - f * f;
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let sin_lat = lat.sin();
        let cos_lat = lat.cos();
        let n = a / (1.0 - e2 * sin_lat * sin_lat).sqrt();
        ItrfPosition {
            x: (n + alt_m) * cos_lat * lon.cos(),
            y: (n + alt_m) * cos_lat * lon.sin(),
            z: (n * (1.0 - e2) + alt_m) * sin_lat,
        }
    }

    pub fn as_vector(&self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    pub fn baseline_to(&self, other: &ItrfPosition) -> [f64; 3] {
        [
            other.x - self.x,
            other.y - self.y,
            other.z - self.z,
        ]
    }

    pub fn magnitude(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
}

#[derive(Debug, Clone)]
pub struct AntennaElement {
    pub id: usize,
    pub position: ItrfPosition,
    pub label: String,
}

impl AntennaElement {
    pub fn new(id: usize, position: ItrfPosition, label: String) -> Self {
        AntennaElement { id, position, label }
    }
}

#[derive(Debug, Clone)]
pub struct AntennaArray {
    pub antennas: Vec<AntennaElement>,
    pub reference_position: ItrfPosition,
}

impl AntennaArray {
    pub fn new(antennas: Vec<AntennaElement>, reference: ItrfPosition) -> Self {
        AntennaArray {
            antennas,
            reference_position: reference,
        }
    }

    pub fn n_antennas(&self) -> usize {
        self.antennas.len()
    }

    pub fn baseline_vectors(&self) -> Vec<[f64; 3]> {
        self.antennas
            .iter()
            .map(|a| self.reference_position.baseline_to(&a.position))
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Lst {
    pub radians: f64,
}

impl Lst {
    pub fn from_mjd(mjd: f64) -> Self {
        let t = (mjd - 51544.5) / 36525.0;
        let gmst = 280.460_618_37
            + 360.985_647_366_29 * (mjd - 51544.5)
            + 0.000_387_933 * t * t
            - t * t * t / 38_710_000.0;
        let gmst_deg = gmst % 360.0;
        let gmst_rad = gmst_deg.to_radians();
        Lst { radians: gmst_rad }
    }

    pub fn from_unix_epoch(unix_secs: f64, lon_rad: f64) -> Self {
        let mjd = (unix_secs / 86400.0) + 2440587.5 - 2400000.5;
        let mut lst = Lst::from_mjd(mjd);
        lst.radians += lon_rad;
        lst.radians = lst.radians % (2.0 * PI);
        if lst.radians < 0.0 {
            lst.radians += 2.0 * PI;
        }
        lst
    }

    pub fn rad(&self) -> f64 {
        self.radians
    }
}

#[derive(Debug, Clone)]
pub struct GeometricDelay {
    pub antenna_id: usize,
    pub delay_secs: f64,
    pub delay_samples: i64,
    pub phase_rad: f64,
    pub baseline: [f64; 3],
}

pub struct DelayEngine;

impl DelayEngine {
    pub fn compute_delays(
        array: &AntennaArray,
        source: &EquatorialCoords,
        lst: Lst,
        sample_rate_hz: f64,
        center_frequency_hz: f64,
    ) -> Vec<GeometricDelay> {
        let ha = lst.rad() - source.ra_rad();

        let s = [
            ha.cos() * source.dec_rad().cos(),
            ha.sin() * source.dec_rad().cos(),
            source.dec_rad().sin(),
        ];

        let baselines = array.baseline_vectors();

        baselines
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let dot = b[0] * s[0] + b[1] * s[1] + b[2] * s[2];
                let geometric_delay = -dot / SPEED_OF_LIGHT;
                let delay_samples = (geometric_delay * sample_rate_hz).round() as i64;
                let phase = -2.0 * PI * center_frequency_hz * geometric_delay;

                GeometricDelay {
                    antenna_id: array.antennas[i].id,
                    delay_secs: geometric_delay,
                    delay_samples,
                    phase_rad: phase,
                    baseline: *b,
                }
            })
            .collect()
    }

    pub fn compute_delay_matrix(
        array: &AntennaArray,
        source: &EquatorialCoords,
        lst: Lst,
        sample_rate_hz: f64,
        center_frequency_hz: f64,
        n_time_steps: usize,
        time_step_secs: f64,
    ) -> Vec<Vec<GeometricDelay>> {
        (0..n_time_steps)
            .map(|t| {
                let cur_lst = Lst {
                    radians: lst.rad() + (t as f64) * time_step_secs * EARTH_ROTATION_RATE,
                };
                Self::compute_delays(array, source, cur_lst, sample_rate_hz, center_frequency_hz)
            })
            .collect()
    }

    pub fn snell_refraction_index(
        _source_dec: f64,
        zenith_angle: f64,
        n_layer: f64,
    ) -> f64 {
        let sin_theta = zenith_angle.sin();
        let sin_refracted = sin_theta / n_layer;
        let refracted_angle = sin_refracted.asin();
        refracted_angle
    }

    pub fn far_field_delay_correction(
        baseline: &[f64; 3],
        source: &EquatorialCoords,
        lst: Lst,
        frequency_hz: f64,
    ) -> f64 {
        let ha = lst.rad() - source.ra_rad();
        let s = [
            ha.cos() * source.dec_rad().cos(),
            ha.sin() * source.dec_rad().cos(),
            source.dec_rad().sin(),
        ];
        let dot = baseline[0] * s[0] + baseline[1] * s[1] + baseline[2] * s[2];
        -2.0 * PI * frequency_hz * dot / SPEED_OF_LIGHT
    }
}

pub fn precession_correct(ra: f64, dec: f64, from_epoch: f64, to_epoch: f64) -> (f64, f64) {
    let t = (to_epoch - from_epoch) / 100.0;
    let t2 = t * t;
    let t3 = t2 * t;

    let zeta = (0.017_998 * t + 0.000_301 * t2 + 0.000_011 * t3).to_radians() / 3600.0;
    let z = (0.017_998 * t + 0.000_314 * t2 + 0.000_017 * t3).to_radians() / 3600.0;
    let theta = (0.017_452 * t - 0.000_247 * t2 + 0.000_012 * t3).to_radians() / 3600.0;

    let (sa, ca) = (ra - zeta).sin_cos();
    let (sd, cd) = dec.sin_cos();
    let (sth, cth) = theta.sin_cos();

    let new_dec = (sd * cth + cd * sth * ca).asin();
    let new_ra = ra + z + (sd * sth - cd * cth * sa).atan2(cd * cth / ca.cos());

    (new_ra, new_dec)
}

pub fn nutation_offset(jd: f64) -> (f64, f64) {
    let t = (jd - 2451545.0) / 36525.0;
    let omega = (125.044_52 - 1934.136_261 * t).to_radians();
    let dpsi = -17.2 * omega.sin() / 3600.0;
    let deps = 9.2 * omega.cos() / 3600.0;
    (dpsi.to_radians(), deps.to_radians())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_direction_vector() {
        let src = EquatorialCoords::new(0.0, 90.0);
        let v = src.direction_vector();
        assert!((v[2] - 1.0).abs() < 1e-10);
        assert!(v[0].abs() < 1e-10);
        assert!(v[1].abs() < 1e-10);
    }

    #[test]
    fn test_geodetic_roundtrip() {
        let pos = ItrfPosition::from_geodetic(30.0, 30.0, 100.0);
        assert!(pos.x > 0.0);
        assert!(pos.y > 0.0);
        assert!(pos.z > 0.0);
        let r = (pos.x*pos.x + pos.y*pos.y + pos.z*pos.z).sqrt();
        assert!((r / 6_378_000.0 - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_delay_computation() {
        let ref_pos = ItrfPosition::new(0.0, 0.0, 0.0);
        let ant1 = AntennaElement::new(0, ItrfPosition::new(100.0, 0.0, 0.0), "A0".into());
        let ant2 = AntennaElement::new(1, ItrfPosition::new(-100.0, 0.0, 0.0), "A1".into());
        let array = AntennaArray::new(vec![ant1, ant2], ref_pos);
        let source = EquatorialCoords::new(0.0, 0.0);
        let lst = Lst { radians: 0.0 };

        let delays = DelayEngine::compute_delays(&array, &source, lst, 1e9, 1.4e9);
        assert_eq!(delays.len(), 2);
        assert!(delays[0].delay_secs.abs() > 0.0);
    }
}
