package com.metawebthree.mes.adapter.http.controller;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.mes.application.command.MaterialRequirementCommandService;
import com.metawebthree.mes.common.MesPermissions;
import com.metawebthree.mes.domain.entity.MaterialRequirement;
import com.metawebthree.mes.domain.repository.MaterialRequirementRepository;
import java.math.BigDecimal;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

@RestController
@RequestMapping("/api/mes/material-requirements")
public class MaterialRequirementController {

    private final MaterialRequirementRepository repository;
    private final MaterialRequirementCommandService commandService;

    public MaterialRequirementController(
            MaterialRequirementRepository repository,
            MaterialRequirementCommandService commandService) {
        this.repository = repository;
        this.commandService = commandService;
    }

    public record QuantityRequest(@NotNull @Positive BigDecimal quantity) {}

    @GetMapping("/{id}")
    @RequirePermission(MesPermissions.WORK_ORDER_READ)
    public MaterialRequirement getById(@PathVariable Long id) {
        return repository.findById(id)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND));
    }

    @GetMapping("/work-order/{workOrderNo}")
    @RequirePermission(MesPermissions.WORK_ORDER_READ)
    public MaterialRequirement getByWorkOrderNo(@PathVariable String workOrderNo) {
        return repository.findByWorkOrderNo(workOrderNo)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND));
    }

    @PostMapping("/{id}/confirm")
    @RequirePermission(MesPermissions.WORK_ORDER_UPDATE)
    public MaterialRequirement confirm(@PathVariable Long id) {
        return commandService.confirm(id);
    }

    @PostMapping("/{id}/cancel")
    @RequirePermission(MesPermissions.WORK_ORDER_UPDATE)
    public MaterialRequirement cancel(@PathVariable Long id) {
        return commandService.cancel(id);
    }

    @PostMapping("/{id}/items/{itemId}/issue")
    @RequirePermission(MesPermissions.WORK_ORDER_UPDATE)
    public MaterialRequirement issue(
            @PathVariable Long id,
            @PathVariable Long itemId,
            @Valid @RequestBody QuantityRequest request) {
        return commandService.issueItem(id, itemId, request.quantity());
    }

    @PostMapping("/{id}/items/{itemId}/cancel-issue")
    @RequirePermission(MesPermissions.WORK_ORDER_UPDATE)
    public MaterialRequirement cancelIssue(
            @PathVariable Long id,
            @PathVariable Long itemId,
            @Valid @RequestBody QuantityRequest request) {
        return commandService.cancelIssueItem(id, itemId, request.quantity());
    }

    @PostMapping("/{id}/items/{itemId}/scrap")
    @RequirePermission(MesPermissions.WORK_ORDER_UPDATE)
    public MaterialRequirement recordScrap(
            @PathVariable Long id,
            @PathVariable Long itemId,
            @Valid @RequestBody QuantityRequest request) {
        return commandService.recordScrap(id, itemId, request.quantity());
    }
}
