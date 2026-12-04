"""Settings and launch for the optional MoCapAnything V2 (animal / custom rig) worker."""

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)


class Mca2Workspace:

    def build_mca2_settings(self):
        from .mca2_options import FACING_HELP, FACINGS, PROMPT_HELP, RIG_HELP
        from .tooltips import tooltip_text

        page = QWidget()
        page.setProperty('motion_tool', 'mca2')
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignTop)
        group = QGroupBox('MCA2 Custom Rig')
        box = QVBoxLayout(group)
        box.setSpacing(7)
        layout.addWidget(group)

        def file_row(label, help_text, caption, pattern):
            box.addWidget(QLabel(label))
            row = QHBoxLayout()
            edit = QLineEdit()
            edit.setToolTip(tooltip_text(help_text))
            edit.editingFinished.connect(self.mca2_settings_changed)
            browse = QPushButton('Browse…')

            def choose():
                path, _ = QFileDialog.getOpenFileName(self, caption, edit.text(), pattern)
                if path:
                    edit.setText(path)
                    self.mca2_settings_changed()

            browse.clicked.connect(choose)
            row.addWidget(edit, 1)
            row.addWidget(browse)
            box.addLayout(row)
            return edit, browse

        self.mca2_rig, self.mca2_rig_browse = file_row('Rig (FBX)', RIG_HELP, 'Choose a rigged FBX', 'FBX (*.fbx)')
        box.addWidget(QLabel('Rig Facing'))
        self.mca2_facing = QComboBox()
        for key, label in FACINGS.items():
            self.mca2_facing.addItem(label, key)
        self.mca2_facing.setToolTip(tooltip_text(FACING_HELP))
        self.mca2_facing.currentIndexChanged.connect(self.mca2_settings_changed)
        box.addWidget(self.mca2_facing)
        box.addWidget(QLabel('Subject (SAM 3.1 prompt)'))
        self.mca2_prompt = QLineEdit('animal')
        self.mca2_prompt.setToolTip(tooltip_text(PROMPT_HELP))
        self.mca2_prompt.editingFinished.connect(self.mca2_settings_changed)
        box.addWidget(self.mca2_prompt)
        self.mca2_mask_video, self.mca2_mask_browse = file_row(
            'Mask Video (optional)', 'A white-on-black subject mask video with the same frames as the source. '
            'When set, it replaces SAM 3.1.', 'Choose a mask video', 'Video (*.mp4 *.mov *.mkv *.avi)')
        box.addWidget(QLabel('Contact Joints (correction)'))
        self.mca2_contacts = QLineEdit()
        self.mca2_contacts.setPlaceholderText('Automatic: low leg ends')
        self.mca2_contacts.setToolTip(tooltip_text(
            'Joints that touch the floor, comma-separated, for Motion Correction with Enable Correction. '
            'Leave empty to use the rig\'s low leaf joints (paws, hooves). Apply Correction to update.'))
        box.addWidget(self.mca2_contacts)
        self.mca2_notice = QLabel()
        self.mca2_notice.setObjectName('muted')
        self.mca2_notice.setWordWrap(True)
        self.mca2_notice.hide()
        box.addWidget(self.mca2_notice)
        self.model_pages.addWidget(page)

    def mca2_options(self):
        from .mca2_options import options
        return options({'rig': self.mca2_rig.text(), 'facing': self.mca2_facing.currentData(),
                        'prompt': self.mca2_prompt.text() or 'animal', 'mask_video': self.mca2_mask_video.text()})

    def restore_mca2_options(self, value, correction=None):
        from .mca2_options import options
        try:
            value = options(value)
        except ValueError:
            value = options()
        for control in (self.mca2_rig, self.mca2_prompt, self.mca2_mask_video, self.mca2_facing):
            control.blockSignals(True)
        self.mca2_rig.setText(value['rig'])
        self.mca2_prompt.setText(value['prompt'])
        self.mca2_mask_video.setText(value['mask_video'])
        self.mca2_facing.setCurrentIndex(self.mca2_facing.findData(value['facing']))
        if correction is not None:
            from .mca2_correct import options as correction_options
            try:
                self.mca2_contacts.setText(correction_options(correction)['contacts'])
            except ValueError:
                self.mca2_contacts.setText('')
        for control in (self.mca2_rig, self.mca2_prompt, self.mca2_mask_video, self.mca2_facing):
            control.blockSignals(False)

    def mca2_correction_options(self):
        from .mca2_correct import options
        return options({'contacts': self.mca2_contacts.text()})

    def save_mca2_correction(self):
        from .storage import atomic_json
        try:
            path = self.project / 'project.json'
            state = json.loads(path.read_text(encoding='utf-8'))
            state['mca2_correction'] = self.mca2_correction_options()
            atomic_json(path, state)
        except (OSError, ValueError) as error:
            self.show_mca2_start_error(str(error))
            return False
        return True

    def mca2_settings_changed(self, *_):
        if hasattr(self, 'readiness'):
            self.update_readiness()

    def sync_mca2_controls(self):
        for control in (self.mca2_rig, self.mca2_rig_browse, self.mca2_facing, self.mca2_prompt,
                        self.mca2_mask_video, self.mca2_mask_browse, self.mca2_contacts):
            control.setEnabled(not self.busy)
        if self.model_choice.currentData() != 'mca2':
            return
        message = ''
        if self.project is not None:
            try:
                state = json.loads((self.project / 'project.json').read_text(encoding='utf-8'))
                if (state.get('pipeline', {}).get('model') == 'mca2'
                        and state.get('mca2_options') != self.mca2_options()):
                    message = 'MCA2 settings changed. Reconstruct 3D to apply; previous motion is still displayed.'
            except (OSError, ValueError, AttributeError):
                pass
        self.mca2_notice.setText(message)
        self.mca2_notice.setVisible(bool(message))
        self.find_person_button.hide()
        self.people_help_dialog.setText(
            'MCA2 captures one subject, selected with the SAM 3.1 prompt, from one fixed-camera video. '
            'Check the row to show the reconstructed rig.')
        self.run_button.setToolTip('Reconstruct one fixed-camera clip on the chosen rig (animals and other custom rigs).')
        self.export_action.setToolTip('Export the custom rig motion as FBX or BVH.')
        self.run_button.setEnabled(not self.busy and not self.contact_saving)

    def show_mca2_start_error(self, reason):
        message = 'Cannot start MCA2: ' + reason
        self.status.setText(message)
        self.log.append(message)
        QMessageBox.warning(self, 'MCA2', reason)

    def run_mca2(self):
        if self.busy or self.contact_saving:
            return
        if not self.info or not self.video_path:
            self.show_mca2_start_error('Open a video before reconstructing.')
            return
        from .mca2_options import require_rig
        from .mca2_runtime import configuration
        from .models import BY_KEY, missing, ready
        from .offline_jobs import single_root, write_jobs

        try:
            configuration()
            values = self.mca2_options()
            require_rig(values)
            if missing('mca2_assets') or (not values['mask_video'] and not ready(BY_KEY['sam31_people'])):
                self.status.setText('Prepare the missing MCA2 and SAM 3.1 files in Model Manager.')
                self.open_model_manager()
                return
            if not values['mask_video']:
                from .sam31_runtime import location
                location()
            interpolation = self.selected_interpolation()
            if not self.ready_for_interpolation(interpolation):
                return
            start, end = self.processing_range()
            if end - start > 60.001 or round((end - start) * 30) < 4:
                raise ValueError('Trim to 4–1,800 frames at 30 fps (up to 60 seconds).')
            root = self.workspace_root or single_root(self.video_path, self.info)
            _, jobs = write_jobs('mca2', dict(root=str(root), video=str(self.video_path), start=start, end=end,
                                              interpolation=interpolation, correct=self.motion_correction.isChecked(),
                                              correction=self.selected_correction_options(), mca2_options=values,
                                              mca2_correction=self.mca2_correction_options()))
            self.start_jobs(jobs)
        except (OSError, ValueError, RuntimeError) as error:
            self.show_mca2_start_error(str(error))
