import pandapower as pp


def build_and_run_demo_network() -> None:
    net = pp.create_empty_network()

    bus_hv = pp.create_bus(net, vn_kv=20.0, name="HV Bus")
    bus_lv = pp.create_bus(net, vn_kv=0.4, name="LV Bus")

    pp.create_ext_grid(net, bus_hv, vm_pu=1.02, name="Grid Connection")
    pp.create_transformer_from_parameters(
        net,
        hv_bus=bus_hv,
        lv_bus=bus_lv,
        sn_mva=0.63,
        vn_hv_kv=20.0,
        vn_lv_kv=0.4,
        vk_percent=6.0,
        vkr_percent=1.2,
        pfe_kw=1.0,
        i0_percent=0.3,
        shift_degree=0.0,
        name="20kV/0.4kV Transformer",
    )

    pp.create_load(net, bus_lv, p_mw=0.15, q_mvar=0.05, name="Main Load")

    pp.runpp(net)

    print("Bus Results:")
    print(net.res_bus[["vm_pu", "va_degree"]])
    print("\nLine/Trafo Results:")
    print(net.res_trafo[["loading_percent", "p_hv_mw", "q_hv_mvar"]])


if __name__ == "__main__":
    build_and_run_demo_network()
