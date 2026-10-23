// Minimal Verilog-AMS disciplines for ADMS (electrical only), written for this project.
nature Current
  units = "A"; access = I; abstol = 1e-12;
endnature
nature Voltage
  units = "V"; access = V; abstol = 1e-6;
endnature
discipline electrical
  potential Voltage; flow Current;
enddiscipline
