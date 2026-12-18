"""Two immutable channel outlines; coordinates and lengths are in metres."""


def fixed_case(cfg, family):
    if family == 'circle':
        hole = dict(family=family, diameter=cfg.fixed_circle_diameter)
        height = cfg.fixed_circle_diameter
    elif family == 'rectangle':
        hole = dict(family=family, width=cfg.fixed_rectangle_width,
                    height=cfg.fixed_rectangle_height, corner_radius=cfg.corner_radius)
        height = cfg.fixed_rectangle_height
    else:
        raise ValueError(f'Unsupported fixed geometry: {family}')
    hole.update(cx=cfg.fixed_center_x,
                cy=cfg.Ly-cfg.fixed_top_clearance-height/2, rotation=0.0)
    return dict(family=family, holes=[hole])
