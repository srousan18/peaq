OPENQASM 2.0;
include "qelib1.inc";

qreg q[4];
rz(0.5*pi) q[0];
rz(0.5*pi) q[2];
sx q[0];
sx q[2];
rz(1.5*pi) q[0];
rz(0.5*pi) q[2];
cx q[2],q[0];
rz(0.5*pi) q[0];
rz(0.5*pi) q[2];
sx q[0];
sx q[2];
rz(0.5*pi) q[0];
rz(0.5*pi) q[2];
