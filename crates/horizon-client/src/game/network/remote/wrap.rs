//! The world map's east-west wrap on a client (`horizon:cubic_wrap`, branch `earth/worldmap`): the server
//! moved the player and what it holds around them by `dx` blocks, and the client moves everything it
//! holds by the same `dx`, at the packet's place in the stream, in one call.
use super::*;
use horizon_mod_runtime::attachments::Holder as AttachmentHolder;

impl Game<'_> {
    /// `horizon:cubic_wrap`: every packet before this one is in the old x, every one after it in the
    /// new, so the client shifts what it holds now, between two packets, by `wrap.dx` blocks (a
    /// multiple of 16). Nothing is unloaded, requested again or remeshed, and no frame sees a mix.
    ///
    /// Moved, in this order:
    /// - the world, its streaming (meshing and light in flight, the loading centre), every entity and
    ///   the Game-level state keyed by position (`shift_held_columns`, filter: everything);
    /// - the renderer's resident sections, GPU data kept (`Renderer::shift_columns`), and the meshes
    ///   waiting to upload (`pending_uploads`, keyed by section like `remote_cubic_window` does);
    /// - the particles;
    /// - the local player: position, last tick's position, the blocks it remembers touching, the view
    ///   camera, the world spawn, the last death (this level's), the digging in progress and the
    ///   other players' cracks, the open container's block, the locator bar's waypoints, the passages
    ///   the server told of, the picked block of this tick;
    /// - what the connection keeps: the entities the server tracks (position and the base of its
    ///   deltas), their interpolation (`lerps`, `cart_lerps`, `stepped`, `pending_items`), the block
    ///   predictions (block and the player's place then), the placeholder cubes and attachments keyed
    ///   by block entity or column, the view centre the storage is counted from, the last position
    ///   sent (so the next tick sends no jump), the use and dig targets;
    /// - the far view's continuous frame (`far_frame.after_wrap`).
    ///
    /// Left as they are, on purpose: velocities and every other relative quantity; the far terrain's
    /// own data (it samples a periodic projection and reads `far_frame`); the columns of other levels
    /// the connection views (`viewed`); a player's chat, inventory and the like.
    ///
    /// Answered with `AcceptTeleportation(wrap.teleport_id)` from the player's new place, as for any
    /// teleport; until it arrives the server ignores the player's movement.
    pub(in crate::game) fn remote_cubic_wrap(&mut self, wrap: horizon_protocol::cubic::Wrap) {
        let dx = wrap.dx;
        if dx == 0 || dx % 16 != 0 {
            log::warn!("Horizon: a bad cubic wrap by {dx}: ignored");
        } else {
            self.shift_everything(dx);
        }
        let (at, yaw, pitch) = match self.player.as_ref() {
            Some(player) => {
                let p = player.position;
                ([p.x, p.y, p.z], self.yaw, self.pitch)
            }
            None => ([0.0; 3], self.yaw, self.pitch),
        };
        self.send(S::AcceptTeleportation(play::AcceptTeleportation {
            id: wrap.teleport_id,
            x: at[0],
            y: at[1],
            z: at[2],
            yaw,
            pitch,
        }));
    }

    /// The steps of `remote_cubic_wrap`.
    fn shift_everything(&mut self, dx: i32) {
        let dcx = dx >> 4;
        let fdx = f64::from(dx);
        // The core: world, streaming, entities, Game-level positions.
        self.shift_held_columns(dx, &|_| true, true);
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.shift_columns(dcx);
        }
        for (key, _) in &mut self.pending_uploads {
            key.0 += dcx;
        }
        self.particles.shift_x(fdx);
        self.shift_local_player(dx);
        if let Some(r) = self.remote.as_mut() {
            r.shift_connection(dx);
        }
        self.far_frame.after_wrap(dx);
    }

    /// The local player and the views, interactions and screens that name its place.
    fn shift_local_player(&mut self, dx: i32) {
        let fdx = f64::from(dx);
        if let Some(player) = self.player.as_mut() {
            player.shift_x(dx);
        }
        self.previous_position.x += fdx;
        self.shift_flight(dx);
        if let Some(spawn) = self.spawn.as_mut() {
            spawn.x += fdx;
        }
        self.view.position[0] += fdx;
        self.view.eye[0] += fdx;
        if let Some((camera, ..)) = self.locator_camera.as_mut() {
            camera[0] += fdx;
        }
        // This level's last death only: another dimension's is a place in another world.
        let level = self.remote.as_ref().map(|r| r.level.clone());
        if let Some((dimension, pos)) = self.level.last_death.as_mut()
            && level.as_deref() == Some(dimension.as_str())
        {
            pos[0] += dx;
        }
        self.waypoints.shift_x(dx);
        self.passages.shift_held(dx);
        // Digging, and the other players' cracks.
        if let Some(mining) = self.mining.as_mut() {
            mining.pos[0] += dx;
        }
        for (pos, ..) in self.destroying.values_mut() {
            pos[0] += dx;
        }
        // The open container's block and the table the craft grid belongs to.
        for pos in [&mut self.craft_table, &mut self.sleeping]
            .into_iter()
            .flatten()
        {
            pos[0] += dx;
        }
        for (_, pos) in self
            .player_beds
            .iter_mut()
            .filter(|(dim, _)| *dim == self.dim)
        {
            pos[0] += dx;
        }
        for (x, ..) in self.container.iter_mut().chain(self.ender_open.iter_mut()) {
            *x += dx;
        }
        if let Some(((x, ..), _)) = self.open_container_slots.as_mut() {
            *x += dx;
        }
        // The pick is made once a tick: this tick's answer is for the old place.
        self.tick_hit.set(None);
        if let Some(([x, y, z], time)) = self.water_plane_scan.get() {
            self.water_plane_scan.set(Some(([x + dx, y, z], time)));
        }
    }
}

impl Remote {
    /// What the connection keeps by place, moved `dx` blocks along x (`Game::remote_cubic_wrap`).
    fn shift_connection(&mut self, dx: i32) {
        let dcx = dx >> 4;
        let fdx = f64::from(dx);
        for tracked in self.entities.values_mut() {
            tracked.position[0] += fdx;
            tracked.codec_base[0] += fdx;
        }
        for lerp in self.lerps.values_mut() {
            lerp.target[0] += fdx;
        }
        for lerp in self.cart_lerps.values_mut() {
            for step in lerp.pending.iter_mut().chain(lerp.current.iter_mut()) {
                step.position.x += fdx;
            }
            lerp.old.position.x += fdx;
        }
        for stepped in self.stepped.values_mut() {
            stepped.shift_x(fdx);
        }
        for (at, _) in self.pending_items.values_mut() {
            at[0] += fdx;
        }
        // Block predictions: the block and where the player was when it was made.
        self.predictions = std::mem::take(&mut self.predictions)
            .into_iter()
            .map(|([x, y, z], mut prediction)| {
                prediction.player_pos[0] += fdx;
                ([x + dx, y, z], prediction)
            })
            .collect();
        if let Some(pos) = self.use_target.as_mut() {
            pos[0] += dx;
        }
        if let Some((pos, _)) = self.placing.as_mut() {
            pos[0] += dx;
        }
        if let Some((pos, ..)) = self.destroying.as_mut() {
            pos[0] += dx;
        }
        self.chunk_center.0 += dcx;
        self.position_sender.shift_x(fdx);
        // Columns the server has not sent the cubes of yet stay waited for, where they now are.
        self.cubic_placeholders = std::mem::take(&mut self.cubic_placeholders)
            .into_iter()
            .map(|((x, z), mask)| ((x + dcx, z), mask))
            .collect();
        self.attachments = std::mem::take(&mut self.attachments)
            .into_iter()
            .map(|(holder, attachments)| {
                let holder = match holder {
                    AttachmentHolder::BlockEntity([x, y, z]) => {
                        AttachmentHolder::BlockEntity([x + dx, y, z])
                    }
                    AttachmentHolder::Chunk([x, z]) => AttachmentHolder::Chunk([x + dcx, z]),
                    other => other,
                };
                (holder, attachments)
            })
            .collect();
    }
}
