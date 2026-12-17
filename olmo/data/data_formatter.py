"""Class for applying prompt templates and other example formatting decisions

This class converts plain, unformatted examples into examples in our message format with natural
language prompts and outputs, for example, converting a (points, query) pair into a natural
language question and a natural language + points response.
"""
import math
import random
import re
import string
from collections import ChainMap, Counter
from dataclasses import replace
from functools import cache, lru_cache
from typing import Optional, Dict, Tuple

import numpy as np

from olmo.data.molmo2_prompts import GENERAL_PROMPTS_MOLMO2
from olmo.message import MessageTree, AssistantMessage, UserMessage, \
    InterleavedText, ImageMsg, VideoMsg, PLACEHOLDER, Points, Points3D, PointsNormal, VideoPoints, \
    VideoTracks, BoundingBoxes, Segmentation, BoundingBoxes3D, CameraParam
from olmo.config import BaseConfig
from olmo.preprocessing.multiple_choice_templates import template_mc_question
from olmo.preprocessing.point_formatter import UnifiedPointFormatter
from olmo.util import parse_timestamp


GENERAL_PROMPTS_V1 = {
    "short_answer": [
        "Answer this question very briefly\n{question}",
        "{question} Answer with a few words",
        "{question} Respond very briefly",
        "{question} Answer directly without any details, explanation, or elaboration",
        "I have a question about this image, please answer it very briefly: {question}",
        "Question: {question} Short Answer:",
        "Question: {question}\nShort Answer:",
        '{question}\nAnswer the question as briefly as possible.',
        'Answer very briefly:\n{question}',
        'The question "{question}" can be answered using the image. A short answer is',
        "{question} Based on the image, respond to this question with a short answer:",
        "{question} Short answer:",
        "{question} A short answer to the question is",
        "Give a short, matter-of-fact answer to this question: {question}",
        "Give me a simple, direct answer to this question, do not elaborate or explain your answer:\n{question}"
    ],
    "short_caption": [
        'Caption the image with 1 or two sentences',
        'Write a very short description of this image.',
        'Briefly describe the image.',
        'Look and this image, and then summarize it in a sentence or two.',
        'Write a brief caption describing the image',
        'Brief Caption:',
        'A short image caption:',
        'A short image description',
        'Briefly describe the content of the image.',
        'Can you give me one sentence summary of the picture?',
        'How would you describe this image in a sentence or two?',
    ],
    "long_caption": [
        'Describe this image.',
        'Describe this image',
        'describe the image',
        'Write a long description of this image.',
        'caption the picture',
        'Caption',
        'caption',
        'Construct a long caption for this image',
        'Generate a caption',
        'Create a detailed caption',
        'Write a long caption',
        'Describe this image in detail',
        'Describe this',
        'describe this',
        'Caption this',
        'What can be seen in this image?',
        'What do you see in the image?',
        'Look at this photo carefully and then tell me about it in detail',
        'Write a long description of this image',
        'Tell me about this picture.',
        'Write a paragraph about this image.',
        'Look at this image carefully and then describe it in detail',
        'Generate a long caption about this image.'
    ],
    "video_motion_caption": [
        "Describe the motion in this video.",
        "Describe the motion in this clip",
        "describe the motion in the video",
        "Motion-focused caption",
        "motion-focused caption",
        "Create a detailed video caption centered on motion",
        "Describe this video in detail with attention to motion cues",
        "Caption this video with a focus on motion",
        "Tell me about the motion in this video.",
        "Watch the clip closely and describe the motion in detail",
    ],
    "video_object_caption": [
        "Caption the {object} in the video with 1 or two sentences.",
        "Write a very short description of the {object} in this video.",
        "Briefly describe the {object} in the video.",
        "Look at the {object} in this video, and then summarize it in a sentence or two.",
        "Write a brief caption describing the {object} in this video.",
        "Brief caption of the {object} in the video:",
        "A short video caption for the {object}:",
        "A short description of the {object} in the video.",
        "Can you give me one sentence summarizing the {object} in this video?",
        "How would you describe the {object} in this video in a sentence or two?"
    ],
    "video_clip_caption_start_end": [
        'Describe this video from {start_time} to {end_time}.',
        'describe the video from {start_time} to {end_time}.',
        'Write a long description of this video from {start_time} to {end_time}.',
        'caption the video from {start_time} to {end_time}.',
        'Caption {start_time} to {end_time}.',
        'caption {start_time} to {end_time}.',
        'Construct a long caption for this video from {start_time} to {end_time}.',
        'Generate a caption for {start_time} to {end_time}.',
        'Create a detailed caption for {start_time} to {end_time}.',
        'Write a long caption for {start_time} to {end_time}.',
        'Describe this video in detail from {start_time} to {end_time}.',
        'Describe this from {start_time} to {end_time}.',
        'describe this from {start_time} to {end_time}.',
        'Caption this from {start_time} to {end_time}.',
        'What can be seen in this video from {start_time} to {end_time}?',
        'What do you see in the video from {start_time} to {end_time}?',
        'Look at this video carefully from {start_time} to {end_time} and then tell me about it in detail',
        'Write a long description of this video from {start_time} to {end_time}.',
        'Tell me about this video from {start_time} to {end_time}.',
        'Write a paragraph about this video from {start_time} to {end_time}.',
        'Generate a long caption about this video from {start_time} to {end_time}.',
    ],
    "video_clip_caption_start_end_in_seconds": [
        'Describe this video from {start_time} to {end_time} seconds.',
        'describe the video from {start_time} to {end_time} seconds.',
        'Write a long description of this video from {start_time} to {end_time} seconds.',
        'caption the video from {start_time} to {end_time} seconds.',
        'Caption {start_time} to {end_time} seconds.',
        'caption {start_time} to {end_time} seconds.',
        'Construct a long caption for this video from {start_time} to {end_time} seconds.',
        'Generate a caption for {start_time} to {end_time} seconds.',
        'Create a detailed caption for {start_time} to {end_time} seconds.',
        'Write a long caption for {start_time} to {end_time} seconds.',
        'Describe this video in detail from {start_time} to {end_time} seconds.',
        'Describe this from {start_time} to {end_time} seconds.',
        'describe this from {start_time} to {end_time} seconds.',
        'Caption this from {start_time} to {end_time} seconds.',
        'What can be seen in this video from {start_time} to {end_time} seconds?',
        'What do you see in the video from {start_time} to {end_time} seconds?',
        'Look at this video carefully from {start_time} to {end_time} seconds and then tell me about it in detail',
        'Write a long description of this video from {start_time} to {end_time} seconds.',
        'Tell me about this video from {start_time} to {end_time} seconds.',
        'Write a paragraph about this video from {start_time} to {end_time} seconds.',
        'Generate a long caption about this video from {start_time} to {end_time} seconds.',
    ],
    "video_frame_caption_timestamp": [
        'Describe this video frame at {timestamp}.',
        'describe the video frame at {timestamp}.',
        'Write a long description of this video frame at {timestamp}.',
        'caption the video at {timestamp}.',
        'Caption the video frame at {timestamp}.',
        'caption the frame at {timestamp}.',
        'What can be seen in this video frame at {timestamp}?',
        'What do you see in the video frame at {timestamp}?',
        'Look at this video frame carefully at {timestamp} and then tell me about it in detail',
        'Write a long description of this video frame at {timestamp}.',
        'Tell me about this video frame at {timestamp}.',
        'Write a paragraph about this video frame at {timestamp}.',
        'Generate a long caption about this video frame at {timestamp}.',
    ],
    "video_frame_caption_timestamp_in_seconds": [
        'Describe this video frame at {timestamp} seconds.',
        'describe the video frame at {timestamp} seconds.',
        'Write a long description of this video frame at {timestamp} seconds.',
        'caption the video at {timestamp} seconds.',
        'Caption the video frame at {timestamp} seconds.',
        'caption the frame at {timestamp} seconds.',
        'What can be seen in this video frame at {timestamp} seconds?',
        'What do you see in the video frame at {timestamp} seconds?',
        'Look at this video frame carefully at {timestamp} seconds and then tell me about it in detail',
        'Write a long description of this video frame at {timestamp} seconds.',
        'Tell me about this video frame at {timestamp} seconds.',
        'Write a paragraph about this video frame at {timestamp} seconds.',
        'Generate a long caption about this video frame at {timestamp} seconds.',
    ],
    "video_clip_transcript_start_end": [
        'Describe this video as if you are a person speaking from {start_time} to {end_time}.',
        'Imagine you are a person talking about this video from {start_time} to {end_time}. Generate a transcript of what you would say.',
        "Generate an audio transcript of a person describing this video from {start_time} to {end_time}",
        "Create a transcript of a human describing this video out load from {start_time} to {end_time}",
        "Describe this from {start_time} to {end_time} in this style of a human talking",
    ],
    "video_clip_transcript_start_end_in_seconds": [
        'Describe this video as if you are a person speaking from {start_time} to {end_time} seconds.',
        'Imagine you are a person talking about this video from {start_time} to {end_time} seconds. Generate a transcript of what you would say.',
        "Generate an audio transcript of a person describing this video from {start_time} to {end_time} seconds",
        "Create a transcript of a human describing this video out load from {start_time} to {end_time} seconds",
        "Describe this from {start_time} to {end_time} seconds in this style of a human talking",
    ],
    "long_caption_no_pointing": [
        'Describe this image in detail, but without any pointing.',
        'Write a long description of this image, do not produce any points.',
        'Tell me about this picture, use plain text only.',
        'Generate a plain text description of this caption',
        "What is in this image?\nNo pointing\nGive lots of detail"
        "Write a long caption.\nDo not use image coordinates\nOutput a full paragraph"
    ],
    "transcript": [
        'Describe this image as if you are a person speaking',
        'Imagine you are a person talking about this image. Generate a transcript of what you would say.',
        "Generate an audio transcript of a person describing this image",
        "Create a transcript of a human describing this image out load",
        "Describe this in this style of a human talking",
    ],
    "refexp_pointing": [
        'Where is the \"{refexp}\"?',
        'Point to {refexp}',
        'point at {refexp}',
        'Find the {refexp}.',
        'Which object in the image does \"{refexp}\" refer to?',
        'Locate the object \"{refexp}\" refers to.',
        'Point to the object that best matches the expression:\n{refexp}\n',
        'What object could be described as: {refexp}.\nPoint:',
        'Referring Expression: {refexp}.\nPoint:',
        'Expression: {refexp}\nPoint to the refexp',
        'Task: Point to the object that best matches the expression.\nExpression: {refexp}\nPoint:',
        'Instruction: Locate the object that matches the expression by returning a point.\nReferring Expression: {refexp}\n',
        'Help me find an object in this image by pointing to the {refexp}',
        'What point of the image might the expression \'{refexp}\' refer to?',
    ],
    "plain": ["{question}"],
    "multiple_choice": [
        "{question}\n{options}\nReturn only the letter of the best answer option",
        "Answer this question by naming one of the provided options:\n{question}\n{options}",
        "{question}\n{options}\nWhat option best answers the question?",
        "{question}\n{options}\nReturn the best answer option",
        "Look at the options, then return the letter of the option that best answers the question.\nQuesiton: {question}\nOptions: {options}",
        "{question}? Select an answer option from:\n{options}",
        "{question}\nSelect an answer option from:\n{options}\n\n",
        "Question: {question}? Options: {options} Answer:",
        "Answer the question by selecting an answer options\nQuestion: {question}\nOptions: {options}",
        "{question}?\n{options}\nReturn only the letter of the correct answer",
        "Help me answer this question: \"{question}\", by stating which of the following options is correct\n{options}."
    ],
    "video_multiple_choice_w_subtitle": [
        "{question}\n{options}\nUse the subtitles as context if needed. Return only the letter of the best answer option.",
        "Answer this question by naming one of the provided options:\n{question}\n{options}\n(Subtitles are available for reference.)",
        "{question}\n{options}\nConsider the subtitles when relevant. What option best answers the question?",
        "{question}\n{options}\nUse the subtitles to guide your reasoning. Return the best answer option.",
        "Look at the options and subtitles, then return the letter of the option that best answers the question.\nQuestion: {question}\nOptions: {options}",
        "{question}? Select an answer option from:\n{options}\n(You may use the subtitles to help.)",
        "{question}\nSelect an answer option from:\n{options}\nUse the subtitles if needed for context.\n",
        "Question: {question}? Options: {options}\nSubtitles may contain useful context. Answer:",
        "Answer the question by selecting an answer option.\nQuestion: {question}\nOptions: {options}\n(Subtitles can provide supporting context.)",
        "{question}?\n{options}\nUse the subtitles if relevant. Return only the letter of the correct answer.",
        "Help me answer this question: \"{question}\", by stating which of the following options is correct\n{options}\nYou can reference the subtitles to decide."
    ],
    "video_multiple_choice_multiple_correct": [
        "{question}\n{options}\nReturn the best answer option(s). In the case of multiple correct options, separate them with newlines.",
        "{question}\n{options}\nWhat option(s) best answers the question? In the case of multiple correct options, separate them with newlines.",
        "{question}\n{options}\nReturn the best answer option(s). In the case of multiple correct options, separate them with newlines.",
        "Look at the options, then return the letter(s) of the option(s) that best answers the question.\nQuesiton: {question}\nOptions: {options}",
        "Question: {question}? Options: {options} Answer:",
    ],
    "pointing": [
        "Point to {label}\nPlease say 'There are none.' if it is not in the image.",
        "Point to all occurrences of \"{label}\"",
        "Point to any {label} in the image",
        "Point to any {label} in the image.",
        "Point: Where are the {label}",
        "Show me where the {label} are",
        "Can you show me where the {label} are?",
        "Show me where the {label} are",
        "Show me where a {label} is",
        "Show me where a {label} is.",
        "If there are any {label} in the image? Show me where they are.",
        "Where are the {label}?",
        "Generate a list of points showing where the {label} are.",
        "Find the \"{label}\".",
        "Find a \"{label}\".",
        "Locate all {label}.",
        "Locate an {label}.",
        "Locate a {label}.",
        "Locate every {label}.",
        "Locate {label}.",
        "Locate the {label}.",
        "Object: {label}\nInstruction: Point to the object.",
        "find {label}",
        "find {label}.",
        "Point to every {label}",
        "find any {label} in the picture",
        "Find the {label}",
        "Find any {label}",
        "Point to a {label}",
        "Point to an {label}",
        "Look for {label} in the image and show me where they are.",
        "Help me find an object in the image by pointing to them.\nObject: {label}.",
        "I am looking for {label}, where can they be found in the image?",
        "Can you see any {label} in the image? Point to them.",
        "Point out each {label} in the image.",
        "Point out every {label} in the image.",
        "Point to the {label} in the image.",
        "Locate each {label} in the image.",
        "Can you point out all {label} in this image?",
        "Please find {label} and show me where they are.",
        "If there are any {label} present, indicate their positions.",
        "If there is a {label} present, indicate its positions.",
        "show me all visible {label}",
        "Mark the {label}.",
        "Mark every {label} in the image.",
        "Tap on the {label}.",
        "Click on each {label}.",
        "Highlight the {label} in the picture.",
        "Pinpoint every {label}.",
        "Put a dot on each {label}.",
        "Tag all the {label}.",
        "Indicate where the {label} are.",
        "Point to {label}. Answer with points only.",
        "Mark each {label}, with no explanation.",
        "Where are the {label}? Just give the points.",
    ],
    "point_count": [
        "How many {label} are there?",
        "How many {label}?",
        "How many {label}.",
        "how many {label}.",
        "how many {label}?",
        "How many \"{label}\" are there in the image?",
        "How many {label} are there in the image?",
        "Tell me how many {label} there are",
        "Tell me how many {label} there are and point to them.",
        "how many {label}",
        "Tell me where each {label} is.",
        "Tell me how many {label} are in the image",
        "count {label}",
        "count every {label}",
        "count each {label}",
        "count {label}.",
        "Count the {label}.",
        "How many {label} do you see?",
        "How many {label} are visible?",
        "Count all the {label}",
        "how mmny {label}?",
        "Count every {label} in the picture.",
        "Count all the {label}",
        "Count each {label}",
        "Point to and count the {label} in the picture.",
        "Point and count {label}",
        "Point to every {label}",
        "Locate the {label} and count them",
        "Locate every {label} and count them",
        "Find all the {label}. How many are there?",
        "Find each {label}. How many are there?",
        "Point at {label} and then tell me the count.",
        "What is the total number of {label} in the image?",
        "What is the number of {label}?",
        "In this image, how many {label} are there?",
        "In all the picture, how many {label} are there?",
        "Point at the {label} and then count them.",
        "Point to all the visible {label} output the total count.",
        "Point to all the {label} visible and output the total count. \nPlease say 'There are none.' if it is not in the image.",
        "Point to all occurrences of \"{label}\" and output the total count.",
        "Show me where the {label} are and output the total count.",
        "Where are the {label}? How many are there?",
        "Generate list of points showing where the {label} are and output the total count.",
        "Object: {label}\nInstruction: Point to the object and output the total count.",
        "find any {label} in the picture and output the total count.",
        "Can you see any {label} in the image? Point to them and output the total count.",
        "Can you point out all {label} in this image? How many are there?",
        "If there are any {label} present, indicate their positions and output the total count.",
        "How many {label} are there in the image? Point to them and output the total count.",
        "How many {label} are there in the image?",
        "Give me the count of {label} in the image.",
        "How many {label} are visible in the image?",
        "How many {label} are there?",
        "In the image, how many {label} are there?",
        "Can you count the number of {label} in the image?",
        "Can you count every {label} in the picture?",
        "Can you see any {label} in the image? How many are there?",
        "Are there any {label} in the image? How many are there?",
        "If you see any {label} in the image, give me the count. Otherwise, say 'There are none.'",
        "Object: {label}\nInstruction: How many are there?",
    ],
    "count_then_point": [
        "Count the {label} in the image, then point to them.",
        "How many {label} are there? Point to them.",
        "Count every {label} in the picture, then point to them.",
        "Locate the {label} and count them, then point to them.",
        "Find all the {label}. How many are there? Point to them.",
        "Find each {label}. How many are there? Point to them.",
    ],
    "only_count": [
        "Count the {label} in the image.",
        "How many {label} are there?",
        "Count every {label} in the picture.",
        "Locate the {label} and count them.",
        "Find all the {label}. How many are there?",
        "Find each {label}. How many are there?",
    ],
    "chain_of_thought": [
        "{question} Provide reasoning steps and then give the short answer.",
    ],
    "multi_image_pointing" : [
        "Find {selected_label} in {selected_images}.",
        "find {selected_label} in {selected_images}.",
        "Point to {selected_label} in {selected_images}.",
        "Point to any {selected_label} in {selected_images}.",
        "Point to all {selected_label} in {selected_images}.",
        "Point to all occurrences of \"{selected_label}\" in {selected_images}.",
        "Can you point to {selected_label} in {selected_images}?",
        "Show me where the {selected_label} are in {selected_images}?",
        "Show me where a {selected_label} is in {selected_images}?",
        "Show me where a {selected_label} is in {selected_images}.",
        "In {selected_images}, point to {selected_label}.",
        # "For each in {selected_images}, point to {selected_label}.",
        # "Mark {selected_label} in {selected_images}.",
        # "Pinpoint the location of {selected_label} in {selected_images}.",
        # "Annotate coordinates for each {selected_label} in {selected_images}.",
        # "Indicate all {selected_label} in {selected_images}.",
        # "For {selected_images}, mark every {selected_label} (provide coordinates per image).",
        # "Locate all {selected_label} in {selected_images} and list their points.",
        # "Tag all visible {selected_label} in {selected_images} with point coordinates.",
        # "Reveal the positions of all {selected_label} in {selected_images}.",
    ],
    "multi_image_point_then_count": [
        "How many {selected_label} are there in {selected_images}?",
        "how many {selected_label} are there in {selected_images}?",
        "How many {selected_label} are there in {selected_images}.",
        "count {selected_label} in {selected_images}?",
        "count every {selected_label} in {selected_images}?",
        "count each {selected_label} in {selected_images}?",
        "count {selected_label} in {selected_images}.",
        "Count the {selected_label} in {selected_images}.",
        "Point then count {selected_label} in {selected_images}.",
        "Point and count {selected_label} in {selected_images}.",
        "Can you point and count {selected_label} in {selected_images}?",
        "Can you point then count {selected_label} in {selected_images}?",
        "Point to {selected_label} in {selected_images}, then count them.",
        "Point to all {selected_label} in {selected_images}, then count them.",
        # "In {selected_images}, point to every {selected_label}, then count them.",
        # "For each in {selected_images}, show all {selected_label}, then provide the total count.",
        # "Mark all occurrences of {selected_label} in {selected_images}, then count how many there are.",
        # "Identify and indicate every {selected_label} visible in {selected_images}, then report the total number.",
        # "Highlight all instances of {selected_label} in {selected_images}, and afterward, give the count.",
        # "Pinpoint the location of each {selected_label} in {selected_images}, then state how many you found.",
        # "Outline every {selected_label} you see in {selected_images}, followed by the total count.",
        # "Annotate coordinates for each {selected_label} in {selected_images}, then sum up how many appear.",
        # "Indicate all {selected_label} in {selected_images}; return the points first, then the total count.",
        # "Show where every {selected_label} appears in {selected_images}, then report the total number.",
        # "For {selected_images}, mark every {selected_label} (provide coordinates per image), then give the overall count.",
        # "Locate all {selected_label} in {selected_images} and list their points, then provide the total number found.",
        # "Tag all visible {selected_label} in {selected_images} with point coordinates, then state the total count.",
        # "Reveal the positions of all {selected_label} in {selected_images}, then count them.",
    ],
    "multi_image_counting": [
        "Total {selected_label} across {selected_images}?",
        "How many {selected_label} are there in total across {selected_images}?",
        "Compute the sum of {selected_label} counts over {selected_images}.",
        "What is the combined number of {selected_label} across all images?",
        "Add up the {selected_label} across {selected_images}; whats the result?",
        "Provide the aggregate count of {selected_label} over {selected_images}.",
        "Across {selected_images}, how many {selected_label} in aggregate?",
        "Whats the total when you sum {selected_label} across {selected_images}?",
        "Give the grand total of {selected_label} across {selected_images}."
    ],
    "multi_image_count_then_point": [
        "Total {selected_label} across {selected_images}? Then point to the result.",
        "How many {selected_label} are there in total across {selected_images}? After answering, point to the total.",
        "Compute the sum of {selected_label} counts over {selected_images}, then point to the total count.",
        "What is the combined number of {selected_label} across all images? Afterwards, point to where the total applies.",
        "Add up the {selected_label} across {selected_images}; what's the result? Then point to the total.",
        "Provide the aggregate count of {selected_label} over {selected_images}, and point to that total after answering.",
        "Across {selected_images}, how many {selected_label} in aggregate? Then point to the total.",
        "What's the total when you sum {selected_label} across {selected_images}? After that, point to the corresponding location.",
        "Give the grand total of {selected_label} across {selected_images}, then point to the total afterward."
    ],
    "most_least_selected_image": [
        "Which image in {selected_images} contains the most {selected_label}?",
        "From {selected_images}, pick the image with the highest {selected_label} count.",
        "Identify the image in {selected_images} with the maximum number of {selected_label}.",
        "In {selected_images}, which image shows the greatest number of {selected_label}?",
        "Which image id leads in {selected_label} count within {selected_images}?",
        "Select the top image by {selected_label} count from {selected_images} (list all if tied).",
        "Which image in {selected_images} has the fewest {selected_label}?",
        "From {selected_images}, pick the image with the lowest {selected_label} count.",
        "Identify the image in {selected_images} with the minimum number of {selected_label}.",
        "In {selected_images}, which image shows the least {selected_label}?",
        "Which image id trails in {selected_label} count within {selected_images}?",
        "Select the bottom image by {selected_label} count from {selected_images} (list all if tied).",
    ],
    "rank_by_cnt": [
        "Rank {selected_images} from fewest to most {selected_label}.",
        "Order {selected_images} by {selected_label} count (ascending).",
        "Sort {selected_images} by number of {selected_label} (low to high).",
        "List {selected_images} in increasing order of {selected_label} frequency.",
        "Arrange {selected_images} from smallest to largest {selected_label} count.",
        "Rank {selected_images} from most to fewest {selected_label}.",
        "Order {selected_images} by {selected_label} count (descending).",
        "Sort {selected_images} by number of {selected_label} (high to low).",
        "List {selected_images} in decreasing order of {selected_label} frequency.",
        "Arrange {selected_images} from largest to smallest {selected_label} count.",
        "Provide a ranking of {selected_images} by {selected_label} count (ties may share a position).",
        "Return {selected_images} sorted by {selected_label} count; keep ties adjacent."
    ],
    "exact_cnt": [
        "Select all images with exactly {n} {selected_label}.",
        "Which images in {selected_images} contain precisely {n} {selected_label}?",
        "Find images where the number of {selected_label} equals {n}.",
        "Return the image ids that have {n} instances of {selected_label} (no more, no fewer).",
        "Choose all images showing exactly {n} occurrences of {selected_label}.",
        "Pick images in {selected_images} with an exact {selected_label} count of {n}.",
        "Identify images whose {selected_label} count is {n}.",
        "Mark the images matching count({selected_label}) = {n}.",
        "List images with {n} and only {n} {selected_label}.",
        "Which images satisfy an exact {selected_label} count of {n}?",
    ],
    "threshold_cnt": [
        "Select images with at least {n} {selected_label}.",
        "Which images have {n} or more {selected_label}?",
        "Return images with no fewer than {n} {selected_label}.",
        "Find images where count({selected_label}) greater than or equal to {n}.",
        "Pick every image whose {selected_label} count meets or exceeds {n}.",
        "Choose images showing a minimum of {n} {selected_label}.",
        "From {selected_images}, list those that contain {selected_label} in quantity greater than or equal to {n}.",
        "Identify images with {selected_label} count not less than {n}.",
        "Select all images that have at least {n} occurrences of {selected_label}.",
        "Which image ids satisfy count({selected_label}) greater than or equal to {n}."
    ],
}


# expression -> image point(s) + a scalar metric distance from the camera.
GENERAL_PROMPTS_V1["3d_pointing"] = [
    "Point to {label} and tell me how far each is from the camera.\nPlease say 'There are none.' if it is not in the image.",
    "Point to all occurrences of \"{label}\" and report each one's distance from the camera.",
    "Point to any {label} in the image, along with its distance from the camera.",
    "Point to any {label} in the image and tell me how far away from the camera it is.",
    "Where are the {label}, and how far is each from the camera?",
    "Show me where the {label} are and how far each one is from the camera.",
    "Can you show me where the {label} are and at what distance from the camera?",
    "Show me where the {label} are, including how far each is from the camera.",
    "Show me where a {label} is and how far it is from the camera.",
    "Show me where a {label} is, and how far away it is.",
    "If there are any {label} in the image, show me where they are and how far from the camera.",
    "Where are the {label} and how far from the camera?",
    "Generate a list of points for the {label}, with the distance from the camera to each.",
    "Find the \"{label}\" and tell me how far it is from the camera.",
    "Find a \"{label}\" and report its distance from the camera.",
    "Locate all {label} with their distances from the camera.",
    "Locate an {label} and tell me how far it is from the camera.",
    "Locate a {label} and indicate its distance from the camera.",
    "Locate every {label} and report how far each one is from the camera.",
    "Locate {label} in the image and give the distance from the camera.",
    "Locate the {label} and tell me the distance from the camera.",
    "Object: {label}\nInstruction: Point to the object and report its distance from the camera.",
    "find {label} with distance from the camera",
    "find {label}, with the distance from the camera.",
    "Point to every {label} along with how far each is from the camera.",
    "find any {label} in the picture and tell me how far from the camera",
    "Find the {label} and how far away it is",
    "Find any {label} and report the distance from the camera",
    "Point to a {label} and give its distance from the camera",
    "Point to an {label} and tell me how far away it is",
    "Look for {label} in the image and show me where they are, including how far from the camera.",
    "Help me find an object in the image by pointing to it.\nObject: {label}. Tell me how far it is from the camera too.",
    "I'm looking for {label} — where is it in the image, and how far from the camera?",
    "Can you see any {label} in the image? Point to them and say how far each is from the camera.",
    "Point out each {label} in the image and indicate its distance from the camera.",
    "Point out every {label} in the image with its distance from the camera.",
    "Point to the {label} in the image and tell me how far away from the camera it is.",
    "Locate each {label} in the image along with its distance from the camera.",
    "Can you point out all {label} in this image and how far each is from the camera?",
    "Please find {label} and show me where they are, with their distances from the camera.",
    "If there are any {label} present, indicate their positions and distances from the camera.",
    "If there is a {label} present, indicate its position and distance from the camera.",
    "show me all visible {label} and how far away from the camera they are",
    "How far from the camera is the {label}? Point to it.",
    "Locate {label} and give its distance from the camera.",
    "Give me the image location and camera distance of each {label}.",
    "Find the {label} and report how far it is from the camera.",
    "Point to {label} and report the Euclidean distance from the camera.",
    "Map out the {label} with their distances from the camera.",
    "Point to {label} with camera-distance information.",
    "Show me the {label} with their distances from the camera.",
    "Where are the {label}, and at what distance from the camera?",
    "Where exactly is the {label}, and how far from the camera?",
    "Locate the {label} in the scene and tell me the distance from the camera.",
    "Point to {label} and tell me how far it sits from the camera.",
    "Find {label} and describe how far it is from the camera.",
    "Place the {label} in the scene with their distances from the camera.",
    "I want to know where {label} is and how far from the camera. Can you help?",
    "Could you point out {label} and let me know the distance from the camera?",
    "Tell me where {label} is, and how far it is from the camera.",
    "Can you find {label} and estimate the distance from the camera?",
    "Help me locate {label} and figure out how far it is from the camera.",
    "I need to reach the {label}. Where is it and how far from the camera?",
    "Find {label} and tell me how far from the camera I'd need to go.",
    "Locate {label} — how far is it from where the camera is?",
    "Where is the {label} and how close to the camera is it?",
    "Can you spot {label} and tell me the distance from the camera?",
    "Is there a {label}? If so, where, and how far from the camera?",
    "Do you see any {label}? Point to them and say how far from the camera.",
    "Spot the {label} and point to it — and how far from the camera?",
    "Estimate how far away the {label} is.",
    "Point to the {label} and estimate its distance from the camera.",
    "How far away is the {label}, if it can be measured?",
    "Point to {label} and give the distance from the camera where it can be measured.",
    "What's the depth of the {label}?",
    "How deep in the scene is the {label}?",
    "Point to the {label} and give its depth.",
    "Find each {label} and report its depth.",
    "How many meters away is the {label}?",
    "Point to {label} and give its distance from the camera in meters.",
    "How far is the {label} from the camera, in meters?",
    "3D pointing: {label}",
    "Do 3D pointing for {label}.",
    "Do 3D pointing on every {label}.",
    "Use 3D pointing to locate the {label}.",
    "Object: {label}\nInstruction: 3D pointing.",
    "3D point to the {label}.",
    "Give 3D points for each {label}.",
    "How far away are the {label}?",
    "How far away is {label} from the camera?",
    "Can you tell me how far the {label} are from the camera?",
    "Depth of {label}",
    "Show me the metric depth of {label}",
    "Depth, in meters, for: {label}",
]

# expression -> image point(s) + the surface normal at each, in camera coordinates.
GENERAL_PROMPTS_V1["surface_normal"] = [
    "Point to {label} and give the surface normal at each.\nPlease say 'There are none.' if it is not in the image.",
    "Point to {label} and give the surface normal at each.",
    "Point to all occurrences of \"{label}\" and report the surface normal at each one.",
    "Point to any {label} in the image, along with its surface normal.",
    "Point to any {label} in the image and tell me which way its surface faces.",
    "Where are the {label}, and what is the surface normal at each?",
    "Show me where the {label} are and the surface normal of each.",
    "Can you show me where the {label} are and how their surfaces are oriented?",
    "Show me where a {label} is and its surface normal.",
    "If there are any {label} in the image, show me where they are and their surface normals.",
    "Generate a list of points for the {label}, with the surface normal at each.",
    "Find the \"{label}\" and give the surface normal there.",
    "Find a \"{label}\" and report its surface normal in camera coordinates.",
    "Locate all {label} with their surface normals.",
    "Locate a {label} and indicate which way its surface faces.",
    "Locate every {label} and report the surface normal of each one.",
    "Locate {label} in the image and give the surface normal.",
    "Object: {label}\nInstruction: Point to the object and report its surface normal.",
    "find {label} with surface normal",
    "find {label}, with the surface normal in camera coordinates.",
    "Point to every {label} along with its surface normal.",
    "Find any {label} and report the normal vector of its surface",
    "Point to a {label} and give its surface normal",
    "Point to an {label} and tell me how its surface is oriented",
    "Look for {label} in the image and show me where they are, including their surface normals.",
    "Help me find an object in the image by pointing to it.\nObject: {label}. Give its surface normal too.",
    "Can you see any {label} in the image? Point to them and give the surface normal of each.",
    "Point out each {label} in the image and indicate its surface normal.",
    "Locate each {label} in the image along with the normal vector of its surface.",
    "Can you point out all {label} in this image and how each surface is oriented?",
    "Please find {label} and show me where they are, with their surface normals.",
    "Give me the image location and surface normal of each {label}.",
    "Point to {label} and report the unit surface normal in camera coordinates.",
    "Map out the {label} with their surface normals.",
    "Where exactly is the {label}, and which way does its surface face?",
    "Locate the {label} in the scene and tell me the surface normal.",
    "Tell me where {label} is, and the direction its surface faces.",
    "Do you see any {label}? Point to them and give their surface normals.",
]

# given image point(s) -> each echoed as image x y + the Euclidean distance from the camera.
# Half the templates ask only for the distance: the answer format is the same either way, so the model
# learns to echo the coordinates regardless of how the instruction is phrased.
GENERAL_PROMPTS_V1["point_to_depth"] = [
    "How far are these points from the camera? {points}",
    "For each point in {points}, report its distance from the camera.",
    "Points: {points}\nReport the Euclidean distance from the camera to each.",
    "Estimate the distance from the camera to each of the following points: {points}",
    "Tell me how far each of these is from the camera: {points}",
    "For each of these points, give the image x y and its distance from the camera: {points}",
    "Return each of {points} as image x y plus distance from the camera.",
    "Locate each of {points} and give the distance from the camera.",
    "Depth for {points}",
    "Depth of {points}",
    "depth: {points}",
    "Camera distance to {points}",
    "Estimate depth for {points}",
    "Compute depth on {points}.",
    "What is the depth of {points}?",
    "Tell me the depth of {points}.",
    "For these points: {points}, return the depth",
    "Points: {points}\nReturn the image x y and distance from the camera for each.",
    "Tell me where each of {points} is and how far it is from the camera.",
    # Removed: they don't apply to molmo points
    # "These points are given as image x y on a 0-1000 scale: {points}. How far is each from the camera?",
    # "Input points are in 0-1000 image coordinates: {points}. Return each as x y (0-1000) and distance from the camera.",
]

GENERAL_PROMPTS_V1["camera_pose"] = [
    "Estimate the camera pose of each image relative to the first one.",
    "Give the relative camera pose for every frame here, using the first frame as the reference.",
    "Report each camera's rotation and translation with respect to the first camera.",
    "Recover the relative poses of these cameras. Frame 1 is the reference.",
    "For each image, give its field of view and its pose relative to the first image.",
    "Work out where each of these cameras is, relative to the first.",
    "Register these views: report each camera's pose relative to frame 1.",
    "What is the relative pose of each camera in this sequence?",
]

GENERAL_PROMPTS_V1["camera_intrinsics"] = [
    "What is this camera's field of view?",
    "Estimate the field of view of the camera that took this photo.",
    "Report the horizontal and vertical field of view, in degrees.",
    "How wide is the field of view here? Give the horizontal and vertical angles.",
    "Give the horizontal and vertical field of view of this image, in degrees.",
    "Calibrate this camera: what field of view does it have?",
    "From the image alone, estimate the camera's horizontal and vertical field of view.",
    "What horizontal and vertical angles does this image span?",
    "Recover the field of view of the lens that produced this image.",
    "Tell me the field of view of this shot, horizontal and vertical.",
    "Predict the camera's field of view for this picture.",
    "How many degrees wide and how many degrees tall is the view in this image?",
    "Estimate the camera intrinsics of this image as a field of view.",
    "Field of view of this image?",
    "Work out how wide an angle this camera sees.",
    "Judging by the perspective, what is this camera's field of view?",
]


GENERAL_PROMPTS_V1["video_short_caption"] = [prompt.replace("image", "video").replace("picture", "video").replace("photo", "video") for prompt in GENERAL_PROMPTS_V1["short_caption"]]
GENERAL_PROMPTS_V1["video_long_caption"] = [prompt.replace("image", "video").replace("picture", "video").replace("photo", "video") for prompt in GENERAL_PROMPTS_V1["long_caption"]]
GENERAL_PROMPTS_V1["video_transcript"] = [prompt.replace("image", "video") for prompt in GENERAL_PROMPTS_V1["transcript"]]
GENERAL_PROMPTS_V1["video_short_answer"] = [prompt.replace("image", "video") for prompt in GENERAL_PROMPTS_V1["short_answer"]]
GENERAL_PROMPTS_V1["video_multiple_choice"] = GENERAL_PROMPTS_V1["multiple_choice"]
#TODO: ablate over video multiple choice with subtitles: specific templates vs normal multiple choice templates
GENERAL_PROMPTS_V1["video_multiple_choice_w_subtitle"] =GENERAL_PROMPTS_V1["multiple_choice"]
GENERAL_PROMPTS_V1["video_point"] = [prompt.replace("image", "video").replace("picture", "video").replace("photo", "video") for prompt in GENERAL_PROMPTS_V1["pointing"]]
GENERAL_PROMPTS_V1["video_point_count"] = [prompt.replace("image", "video").replace("picture", "video").replace("photo", "video") for prompt in GENERAL_PROMPTS_V1["point_count"]]
GENERAL_PROMPTS_V1["video_count"] = [prompt.replace("image", "video").replace("picture", "video").replace("photo", "video") for prompt in GENERAL_PROMPTS_V1["only_count"]]
GENERAL_PROMPTS_V1["video_count_point"] = [prompt.replace("image", "video").replace("picture", "video").replace("photo", "video") for prompt in GENERAL_PROMPTS_V1["count_then_point"]]
GENERAL_PROMPTS_V1["v3det_points"] = GENERAL_PROMPTS_V1["pointing"]

# Constants for multi-image pointing tasks
NEGATIVE_LABELS = [
    "umbrella", "wallet", "key", "mirror", "clock", "candle", "towel", "blanket", "pillow",
    "drawer", "curtain", "cabinet", "toaster", "kettle", "microwave", "sink", "bathtub",
    "toilet", "bench", "mailbox", "hydrant", "traffic light", "skateboard", "sign", "bus stop",
    "goat", "duck", "rabbit", "squirrel", "frog", "snake", "bear", "monkey", "elephant", "tiger",
    "tie", "scarf", "belt", "bracelet", "necklace", "earrings", "boots", "sandals", "gloves",
    "pan", "cutting board", "spatula", "ladder", "broom", "mop", "bucket", "tape", "rope",
    "nail", "bolt", "flashlight", "drill", "hammer", "wrench", "pliers", "saw", "camera",
    "flower", "mountain", "river", "lake", "cloud", "moon", "star", "leaf", "sand", "rock",
    "router", "projector", "vacuum", "fan", "washing machine", "printer", "speaker", "headphone",
    "tablet", "poster", "map", "gift", "toy", "ball", "coin", "card", "pen drive", "wine", "beer",
    "sandwich", "salad", "pasta", "bread", "egg", "cheese", "cereal", "pot", "bowl", "plate",
    "toothbrush", "soap", "lamp", "plant", "curtain rod", "bookend", "shovel", "measuring cup",
    "thermos", "remote", "binoculars", "lantern", "stapler", "paintbrush", "trophy", "helmet",
    "mask", "compass", "telescope", "dice", "chessboard", "microphone", "record player", "harp",
    "guitar", "violin", "keyboard instrument", "drum", "trumpet", "skis", "snowboard", "surfboard",
    "tent", "campfire", "sleeping bag", "bin", "scale", "typewriter", "ink bottle", "measuring tape"
]


# Point-Tracking Prompts
GENERAL_PROMPTS_V1["video_point_track_per_frame_default_fps"] = [
    "Track {label}.",
    "track the {label}.",
    "track every {label}.",
    "track each {label}",
    "please track \"{label}\".",
    "Track: {label}",
    "tracking: {label}",
    " track the all {label}",
]
GENERAL_PROMPTS_V1["video_point_track_per_frame"] = [
    "Track {label} in {fps} FPS.",
    "Track {label} at {fps} FPS",
    "Track the {label} in {fps} FPS",
    "Track all instances of '{label}' in this video, sampling at {fps} frames per second. Show the position coordinates at each timestamp.",
    "Follow the {label} throughout this video. Sample positions at {fps} FPS and mark each with coordinates.",
    "Identify and track each {label} in this video clip. Sample at {fps} frames per second and provide point coordinates.",
    "Monitor the movement of all {label} in this video. Sample at {fps} FPS and output their positions as coordinates.",
    "For each {label} in the video, track its position throughout the clip sampling at {fps} FPS. Return coordinates at each sampled frame.",

    # html-v1 format
    "Track all instances of '{label}' in this video, sampling at {fps} frames per second. Show the position coordinates at each timestamp.",
    "For each {label} in the video, track its position throughout the clip sampling at {fps} FPS. Return coordinates at each sampled frame.",
]
GENERAL_PROMPTS_V1["video_point_ground_start_end"] = [
    "For each '{label}' in this video, identify only its first and last appearances with precise coordinates.",
    "Locate when each {label} first appears and last appears in the video. Provide exact coordinates for both moments.",
    "Find the coordinates of {label} at their entry and exit points in this video.",
    "Mark the positions of each {label} at its first and final appearances in the video.",
    "Show where each {label} enters and exits the frame with exact point coordinates.",

    # html-v1 format
    "For each '{label}' in this video, identify only its first and last appearances with precise coordinates.",
    "Show where each {label} enters and exits the frame with exact point coordinates.",
]
GENERAL_PROMPTS_V1["video_single_point_track_per_frame"] = [
    "Track {input_points} in {fps} FPS.",
    "{input_points} track in {fps} FPS.",
    "{input_points} Track the object in {fps} FPS.",

    # Adapt to html-v1 format
    'Track the following point {input_points}. Provide coordinates at {fps} frames per second',
    'Follow this point {input_points} in the video. Sample at {fps} FPS and provide coordinates for each frame.',
    'For the point {input_points}, track its position in every frame of the video at {fps} FPS.',
    'Track the movement of the point {input_points} frame-by-frame at {fps} FPS, providing position coordinates for each frame.',
    'Can you track the point {input_points} throughout the video at {fps} FPS?',
    'Starting from the point {input_points}, track its position at {fps} FPS.',
    'Sample at {fps} FPS and provide coordinates for the point {input_points}.',
    'Object tracking: {input_points} starting position, {fps} FPS rate.',
    'Object tracking: {input_points}, {fps} FPS rate.',

    # "Track the {label} in this video from the starting point {point} at {start_time} seconds. Sample positions at {fps} frames per second and provide coordinates for each frame.",
    # "Follow the {label} starting from the point {point} at {start_time} seconds in this video. Sample at {fps} FPS and output its position coordinates for each frame.",
    # "Monitor the {label} in this video starting from the point {point} at {start_time} seconds. Sample at {fps} FPS and provide its position coordinates for each frame.",
    # "At {fps} FPS, track the {label} from point {point} starting at {start_time} seconds. Provide coordinates for each sampled frame.",
    # "From {start_time} seconds onward, track the {label} starting at point {point}. Sample at {fps} FPS and report coordinates.",
    # "Starting from point {point}, track the {label} when the video reaches {start_time} seconds. Sample positions at {fps} FPS.",
    # "Track motion: {label} object, {point} starting position, {start_time}s begin time, {fps} FPS rate.",
    # "Where does the {label} move from {point} after {start_time}s? Track at {fps} FPS.",
]

GENERAL_PROMPTS_V1["video_point_track_all_frames_with_occlusion"] = [
    "Track the following input points by providing position coordinates for every frame and if they are occluded.\n{input_points}",
    "Follow these points throughout the video, providing position coordinates for every frame and indicating if they are occluded.\n{input_points}",
    "For each of these points, track its position in every frame of the video, noting occlusion status.\n{input_points}",
    "Track the movement of these points frame-by-frame, indicating both position and if it is occluded.\n{input_points}",
    "Can you track these points throughout the video and provide their coordinates for every frame along with occlusion status?\n{input_points}"
]

# 3D-box renderings of the tracking tasks. The vocabulary deliberately overlaps DET3D_PROMPTS so
# the box format transfers from the image 3D-detection leg, while the tracking language keeps it
# distinguishable from single-frame detection on a video.
GENERAL_PROMPTS_V1["video_box3d_track_per_frame_default_fps"] = [
    "Track {label} in 3D.",
    "track the {label} in 3D.",
    "Build 3D boxes for {label} and track them.",
    "Find 3D boxes for every {label} in each frame.",
    "3D tracking: {label}",
    "Do 3D detection for \"{label}\" in every frame.",
]
GENERAL_PROMPTS_V1["video_box3d_track_per_frame"] = [
    "Track {label} in 3D at {fps} FPS.",
    "Track {label} in 3D, sampling at {fps} FPS",
    "Find 3D boxes for {label} in each frame, sampling at {fps} FPS.",
    "Build 3D boxes for every {label} and follow them through the video at {fps} FPS.",
    "3D tracking: {label}, {fps} FPS",
    "Do 3D detection for \"{label}\" in every sampled frame, at {fps} FPS.",
    "Locate each {label} with 3D boxes and track it through this video at {fps} frames per second.",
    "For each {label} in the video, give its 3D box at every sampled frame, sampling at {fps} FPS.",
]
GENERAL_PROMPTS_V1["video_box3d_ground_start_end"] = [
    "For each '{label}' in this video, give a 3D box at its first and last appearance.",
    "Find 3D boxes for {label} when it first appears and when it last appears in the video.",
    "Build 3D boxes for each {label} at its entry and exit points in this video.",
    "Locate each {label} with a 3D box at its first and final appearances in the video.",
    "3D detection: {label}, first and last appearance only.",
]
GENERAL_PROMPTS_V1["video_single_box3d_track_per_frame"] = [
    "Track {input_points} in 3D at {fps} FPS.",
    "{input_points} Track this object in 3D at {fps} FPS.",
    "Starting from the point {input_points}, give the object's 3D box at {fps} FPS.",
    "Build 3D boxes for the object at {input_points} and follow it through the video at {fps} FPS.",
    "Find 3D boxes for the object marked by {input_points} in every frame, sampling at {fps} FPS.",
    "3D tracking: {input_points} starting position, {fps} FPS rate.",
]
## End of Point-Tracking Prompts

STYLE_TO_GENERAL_PROMPT = {
    "vqa2": "short_answer",
    "coco_captioning": "short_caption",
    "gqa": "short_answer",
    "ocr_vqa": "short_answer",
    "tally_qa": "short_answer",
    "text_vqa": "short_answer",
    "okvqa": "short_answer",
    "chart_qa": "short_answer",
    "doc_qa": "short_answer",
    "info_qa": "short_answer",
    "science_qa": "multiple_choice",
    "ai2_diagram": "multiple_choice",
    "a_okvqa_mc": "multiple_choice",
    "a_okvqa_da": "short_answer",
    "long_caption": "long_caption",
    "scifi_charts": "short_answer",
    "scifi_charts_qa": "short_answer",
    "pointing": "pointing",
    "point_count": "point_count",
    "count_then_point": "count_then_point",
    "only_count": "only_count",
    "plain": "plain",
    "camera_intrinsics": "camera_intrinsics",
    "camera_pose": "camera_pose",
}

SEGMENTATION_PROMPTS = [
    "Segment {label}\nPlease say 'There are none.' if it is not in the image.",
    "Segment all occurrences of \"{label}\"",
    "Segment any {label} in the image",
    "Segment any {label} in the image.",
    "Segment: {label}",
    "Build masks for {label}",
    "Segment \"{label}\".",
    "Segment a \"{label}\".",
    "Segment all {label}.",
    "Segment an {label}.",
    "Segment a {label}.",
    "Segment every {label}.",
    "Segment {label}.",
    "Segment the {label}.",
    "Segment the {label}.",
    "Object: {label}\nInstruction: Segment.",
    "Object: {label}\nInstruction: do segmentation.",
    "find {label} and segment",
    "Segment this phrase: {label}",
    "Segment this phrase: \"{label}\"",
    "Build masks for every {label}",
    "Segment any {label} in the picture",
    "Segment any {label}",
    "Segment a {label}",
    "Segment an {label}",
    "Look for {label} in the image and segment them.",
    "Do segmentation.\nObject: {label}.",
    "Find masks for {label}",
    "Find masks for the {label}",
    "Find masks for a {label}",
    "Find masks for an {label}",
    "Can you see any {label} in the image? Segment them.",
    "Segment each {label} in the image.",
    "Segment every {label} in the image.",
    "Segment the {label} in the image.",
    "Segment each {label} in the image.",
    "Can you segment out all {label} in this image?",
    "Please find {label} and segment them.",
    "If there are any {label} present, segment them.",
    "If there is a {label} present, segment it.",
    "Find pixels matching: {label}",
    "Build masks for: \"{label}\"",
    "show me pixels for {label}",
    "Mask the {label}.",
    "Cut out the {label}.",
    "Cut out every {label} in the image.",
    "Outline the {label}.",
    "Separate the {label} from the background.",
    "Select the pixels of the {label}.",
    "Give me a segmentation mask for {label}.",
    "Segment {label}. Just give the masks.",
    "Mask the {label}, with no explanation.",
    "I need masks for every {label} here.",
    "Could you segment the {label} for me?",
    "Can you cut out the {label} for me?",
    "I'd like a mask of each {label}, please.",
]


DET3D_PROMPTS = [
    "Find 3D boxes for {label}\nPlease say 'There are none.' if it is not in the image.",
    "Build 3D boxes for all occurrences of \"{label}\"",
    "Locate {label} in the image using 3D boxes.",
    "3D detection: {label}",
    "Build 3D boxes for {label}",
    "Do 3D detection for \"{label}\".",
    "Do 3D detection for a \"{label}\".",
    "3D detection for all {label}.",
    "Find 3D boxes for an {label}.",
    "Find 3D boxes for a {label}.",
    "Find 3D boxes for every {label}.",
    "Find 3D boxes for {label}.",
    "Find 3D boxes for the {label}.",
    "Do 3D detection on {label}.",
    "Object: {label}\nInstruction: 3D detection.",
    "Object: {label}\nInstruction: do 3D detection.",
    "find {label} and build 3D boxes",
    "Detect {label} in 3D.",
    "Detect all {label} in 3D.",
    "Detect every {label} in 3D and give its box.",
    "Detect the {label} in 3D and return 3D boxes.",
    "Give me 3D bounding boxes for {label}.",
    "Give the 3D bounding box of each {label}.",
    "Draw 3D boxes around every {label}.",
    "Draw a 3D box around each {label}.",
    "Find the 3D bounding boxes of the {label}.",
    "What are the 3D bounding boxes of the {label}?",
    "Could you box the {label} in 3D for me?",
    "I need 3D boxes for every {label} in the image.",
    "Can you give me the 3D boxes of the {label}, please?",
    "I'd like a 3D bounding box for each {label}.",
]

# Single-time 3D detection on a video, worded apart from the tracking prompts
VIDEO_DET3D_PROMPTS = [p.replace("image", "video") for p in DET3D_PROMPTS] + [
    "Detect {label} in 3D in this video.",
    "Detect all {label} in 3D in the video.",
    "Detect each {label} in 3D in this clip.",
    "Give me 3D bounding boxes for {label} in this clip.",
    "Give 3D bounding boxes for the {label} in this video.",
    "Draw 3D boxes around the {label} in this clip.",
    "Find the 3D boxes for {label} in the video.",
    "Detect every {label} in this clip with a 3D box.",
]

# Added to the pointing prompts for multi-image pointing
MULTI_IMAGE_POINTING_PROMPTS = [
    "Point to the {label} in each image.",
    "Point to every {label} in these images.",
    "Point to {label} across all of the images.",
    "Mark each {label} in every photo.",
    "Mark the {label} in these pictures.",
    "Mark all {label} across the photos.",
    "In each of these photos, mark where the {label} are.",
    "Show me where the {label} are in each of these images.",
    "Find the {label} in all of the images.",
    "Locate the {label} in each picture.",
    "Across these images, point to every {label}.",
    "Where are the {label} in these pictures?",
    "Point to every {label} in this set of images.",
    "Go through the pictures and point to each {label}.",
    "Look at each photo in turn and mark the {label}.",
    "In this collection of photos, point to all {label}.",
    "Across the whole set of pictures, mark each {label}.",
    "Check every image in this group and point to the {label}.",
]

# Added to SEGMENTATION_PROMPTS for multi-image segmentation
MULTI_IMAGE_SEGMENTATION_PROMPTS = [
    "Segment the {label} in each image.",
    "Segment every {label} across these images.",
    "Segment {label} in all of the images.",
    "In each of these images, segment the {label}.",
    "Build masks for the {label} in every picture.",
    "Find masks for {label} across the pictures.",
    "Mask each {label} in these photos.",
    "Cut out every {label} in these images.",
    "Cut out the {label} from each photo.",
    "Cut out all {label} across the pictures.",
    "Show me the pixels of the {label} in each image.",
    "Segment every {label} in this set of images.",
    "Go through the pictures and mask each {label}.",
    "Look at each photo in turn and segment the {label}.",
    "In this collection of photos, build masks for all {label}.",
    "Across the whole set of pictures, segment each {label}.",
    "Check every image in this group and mask the {label}.",
]


@cache
def get_expression_templates():
    with open("olmo/templates/referring_expression_templates.txt", "r") as f:
        templates = [x.strip() for x in f.read().split("\n") if x.strip()]
        invalid = [x for x in templates if "{CAT}" not in x]
        if invalid:
            raise ValueError(f"Invalid expression template: {invalid}")
        return templates


def seconds_to_timestamp(seconds, second_decimal_places=2):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = seconds % 60  # Keep decimal
    seconds = f"%0{second_decimal_places+3}.{second_decimal_places}f" % seconds
    formatted = f"{hours:02}:{minutes:02}:{seconds}"
    return formatted


def apply_keywords(prompt, example, keywords):
    for keyword in keywords:
        res = prompt.split("{"+keyword+"}", maxsplit=2)
        prompt = res[0] + example[keyword] + res[1]
    return prompt


def apply_keyword_prompt(prompts, example, rng, keywords=None, dbg=False):
    if isinstance(prompts, list):
        assert keywords is None
        all_keywords = [sorted(re.findall("{([^{}]+)}", x)) for x in prompts]
        keywords = all_keywords[0]
        assert len(keywords) == len(set(keywords)), f"Repeated keywords in {keywords}"
        assert all(keywords == x for x in all_keywords), f"Inconsistent keywords in prompts {all_keywords}"
        assert not any("{" not in word[1:-1] and "}" in word[1:-1] for word in keywords)

        for k in keywords:
            assert k in example, f"Example missing expected field {k}, example={example}"

    if dbg:
        prompt = prompts[0]
    else:
        prompt = prompts[rng.randint(0, len(prompts))]
    return apply_keywords(prompt, example, keywords)


DEMO_STYLES = [
    "point_count",
    "pointing",
    "segmentation",
    "pixmo_seg",
    "cosyn_point",
    "user_qa",
    "long_caption",
    "short_caption",
    "video_long_caption",
    "video_short_caption",
    "video_point_track_per_frame",
    "video_point_track_start_end",
    "video_point_track_all_frames",
    "video_single_point_track_start_end",
    "video_transcript",
    "video_clip_caption_start_end",
    "video_clip_caption_start_end_in_seconds",
    "video_clip_transcript_start_end",
    "video_clip_transcript_start_end_in_seconds",
    "video_frame_caption_timestamp",
    "video_frame_caption_timestamp_in_seconds",
    "correction_qa",
    "text_sft",
    "video_point",
    "video_point_count",
    "video_count",
    "video_count_point",
    "multi_image_pointing",
    "multi_image_counting",
    "multi_image_point_then_count",
    "multi_image_count_then_point",
    "3d_pointing",
    "point_to_depth",
    "point_distance",
    "camera_intrinsics",
    "camera_pose",
    "spatial_da",
    "spatial_codes_da",
    "spatial_depth_da",
]

VIDEO_MC_STYLES = [
    "video_multiple_choice",
    "video_multiple_choice_multiple_correct",
    "video_multiple_choice_w_subtitle"
]

IMAGE_MC_STYLES = [
    "a_okvqa_mc",
    "ai2_diagram_no_letter",
    "ai2_diagram",
    "science_qa",
    "eval_multiple_choice",
    'a_okvqa_mc',
    "multi_image_mc",
    "spatial_mc",
    "spatial_codes_mc",
    "spatial_depth_mc",
    "multi_image_mc_exp",
    "mantis_instruct_mc",
    "eval_multi_image_mc"
]

VIDEO_TRACK_BOX3D_STYLES = {
    # box3d style -> the point-tracking style it renders. Frame selection is shared; only the
    # prompt and the answer rendering differ.
    "video_box3d_track_per_frame": "video_point_track_per_frame",
    "video_box3d_ground_start_end": "video_point_ground_start_end",
    "video_single_box3d_track_per_frame": "video_single_point_track_per_frame",
}

POINT_AS_STYLES = [
    "points_as_3d_det",
    "video_points_as_3d_det",
    "3d_detection_from_jitter",
    "3d_detection_from_jitter_supervised"
] + list(VIDEO_TRACK_BOX3D_STYLES)


SEGMENTATION_STYLES = [
    "refclef_seg", "refcoco_seg", "refcoco+_seg", "refcocog_seg", "entity_seg", "aux_seg",
    "grefcoco_seg", "vg_phrase_cut", "refexp_segmentation", "pixmo_seg", "lvis_seg",
]


def _ix_xy(point) -> Tuple[int, float, float]:
    """`(x, y)` on the first image, or a multi-image `(image_ix, x, y)`."""
    if len(point) == 3:
        return int(point[0]), float(point[1]), float(point[2])
    x, y = point
    return 0, x, y


def build_surface_normal_answer(points, normals, point_scale=None,
                                supervise_normal=True, flags=None) -> InterleavedText:
    """A `<pointsn>` answer: points through the patch head, their normals as the payload.

    The single construction site for every surface-normal leg -- marker, abstain, language-referred,
    and any future leg whose normals are fillers. That is what keeps the depth family's
    `fake_3dpoints` a one-line flag rather than a second answer format, and SNP now has the same
    property.

    Answers are label-less: the SNP prompt already names the query, so restating it would diverge
    from the frozen contract every SNP bench parses.

    A normal of None (or one containing None) marks an unattainable surface. How that renders --
    the `not_attainable` keyword or a `0` flag -- is the grounding preprocessor's `normal_format`
    decision, not this function's.

    `flags` is the per-point label confidence, 1 confident / 2 low; None means all 1.
    """
    coords = [(ix, float(x), float(y), *(n if n is not None else (None, None, None)))
              for (ix, x, y), n in zip(map(_ix_xy, points), normals)]
    return InterleavedText(PLACEHOLDER, multi_modal=[
        PointsNormal(coords, None, point_scale,
                     supervise_normal=supervise_normal,
                     flags=None if flags is None else [int(f) for f in flags])])


@lru_cache(maxsize=16)
def _image_hw_from_path(path: str) -> Tuple[int, int]:
    from olmo.preprocessing.image_preprocessor import load_image
    return load_image(path).shape[:2]


def _fake_fov(image, rng) -> Tuple[float, float]:
    """A plausible (hfov, vfov) for `image` (an array or a path), consistent with its aspect ratio."""
    h, w = image.shape[:2] if hasattr(image, "shape") else _image_hw_from_path(image)
    hfov = rng.uniform(30.0, 100.0)
    vfov = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * h / w))
    return hfov, vfov


class DataFormatter(BaseConfig):
    """
    Applies prompt templates and adds system prompts to construct text inputs/output

    Includes methods for formatting points, video points, and annotated text.
    Also provides methods for converting points to text and formatting video points.
    """
    prompt_templates: str = "none"  # How to template prompts for examples
    system_prompt: Optional[str] = None  # How to generate system prompts
    default_inference_len: Optional[int] = 65  # Inference len for length-conditioned prompting
    select_answer: str = "best"  # How to select answer for questions with many answers
    debug: bool = False  # deterministic mode for debugging
    eval_system_prompt_mapping: Optional[Dict[str, str]] = None # Custom mapping from eval system prompt styles to train styles
    p_choice_content_in_mc: float = 1.0
    template_video_mc_questions: bool = True
    points_decimal_places: int = 1  # Decimal places for points in text
    timestamp_mode: str = "50-percent-seconds"
    output_timestamp_mode: str = "seconds"
    p_multi_point_all_image: float = 0
    det3d_prompt_templates: bool = False  # sample the 3D-detection instruction from DET3D_PROMPTS instead of the base prompt
    det3d_template_rate: float = 0.8
    """Fraction of training 3D-detection prompts without a fov sampled from DET3D_PROMPTS, 0 for
    configs that predate this field"""
    template_unsupervised_detection_categories: bool = False
    points_as_3d_fake_fov: float = 0.0
    """Fraction of points_as_3d_det prompts given a fake FOV, echoed in the camera tag."""
    legacy_surface_normal_nl_prompt: bool = True
    """Render language-referred surface-normal examples (those carrying a `legacy_prompt`) with
    that fixed `user_qa` prompt instead of as the `surface_normal` style with their label."""
    surface_normal_demo_style: bool = False
    """Treat `surface_normal` as one of the `DEMO_STYLES`, so `demo_or_style*` prompts omit its tag"""
    prompt_version: str = "molmo3"
    """Which prompt templates to use: "molmo3" is the current `GENERAL_PROMPTS_V1`, "molmo2" is the
    frozen `GENERAL_PROMPTS_MOLMO2` Molmo2 was trained with (styles it has no templates for fall
    back to the current ones)"""
    max_images: int = 5
    zero_points_as_empty_list: bool = False
    segmentation_prompt: str = "v3"
    det3d_eval_style: str = "user_qa"
    sample_random_initial_point: bool = True  # For video point tracking, whether to sample random initial point

    def _get_scale(self, example):
        """Get scale factor from example."""
        # FIXME need to figure out what this does for multi-image pointing
        if "point_scale" in example:
            # Points are already normalized
            scale = example["point_scale"]
            if isinstance(scale, (tuple, list)):
                return scale
            return [scale, scale]
        elif "image" in example and isinstance(example["image"], np.ndarray):
            h, w = example["image"].shape[:2]
            return [w, h]
        else:
            # Points are in pixel coordinate
            w = example.get("width", example.get("w"))
            h = example.get("height", example.get("h"))
            return [w, h]

    def _select_normalized_human_readable_label(self, example: Dict, rng) -> Tuple[str, str]:
        """Select a normalized label and find its human-readable equivalent."""
        # Get unique normalized labels and select one
        unique_labels = list(set(example["normalized_labels"]))
        selected_normalized_label = rng.choice(unique_labels)

        # Find the original human-readable label for this normalized label
        selected_label = self._find_human_readable_label(example, selected_normalized_label)

        return selected_normalized_label, selected_label

    def _find_human_readable_label(self, example: Dict, normalized_label: str) -> str:
        """Find the original human-readable label for a normalized label."""
        for i, norm_label in enumerate(example["normalized_labels"]):
            if norm_label == normalized_label:
                return example["labels"][i]
        return normalized_label  # fallback

    def format_annotated_text(self, answer, point_annotations):
        raise NotImplementedError()

    def template_options(self, example, is_training, rng):
        labelled_options = "options" in example
        allow_unlabelled = True
        if labelled_options and "answer_idx" in example:
            idx = example["answer_idx"]
            if isinstance(idx, int):
                allow_unlabelled = bool(str(example["options"][idx]).strip())

        # If the correct answer is a blank make sure we label the options we there is
        # something sensible to output
        if not is_training or rng.random() < 0.1:
            # "Standard case that we default to during eval
            # We oversample this case to 100% sure its will covered in the training data
            if labelled_options:
                prefixes = string.ascii_uppercase
                options = example["options"]
                option_text = "\n".join(f"{prefix}. {opt}" for prefix, opt in zip(prefixes, options))
                option_names = prefixes[:len(options)]
                outputs = [
                    f"{name}. {opt}" for name, opt in zip(option_names, options)
                ]
            else:
                options = example["unlabelled_options"]
                option_text = "\n".join(options)
                outputs = options
                option_names = options
            question = example["question"] + "\nOnly return the correct answer option.\n" + option_text
        else:
            question = example["question"]

            if labelled_options:
                options = example["options"]
            else:
                options = example["unlabelled_options"]
            question, option_names, outputs = template_mc_question(
                question, options, rng,
                p_label_options=0.8 if allow_unlabelled else 1.0

            )

        if "answer_idx" in example:
            ans_idx = example["answer_idx"]
            if not (0 <= ans_idx < len(option_names)):
                raise ValueError(f"Invalid answer idx in example: {example}")
            output = outputs[ans_idx]
        else:
            output = None
        return question, output, dict(option_names=option_names)

    def format_options(self, example):
        if "options" in example:
            prefixes = string.ascii_uppercase
            options = example["options"]
            option_text = "\n".join(f"{prefix}. {opt}" for prefix, opt in zip(prefixes, options))
            option_names = prefixes[:len(options)]
        else:
            options = example["unlabelled_options"]
            option_text = "\n".join(options)
            prefixes = options
            option_names = options
        if "answer_idx" in example:
            ans_idx = example["answer_idx"]
            p = random.random()
            if "options" in example and p < self.p_choice_content_in_mc and example.get("content_in_mc", True):
                output = f"{prefixes[ans_idx]}. {options[ans_idx]}"
            else:
                output = prefixes[ans_idx]
        else:
            output = None
        return output, example["question"] + "\n" + option_text + "\n", dict(option_names=option_names)

    def format_bounding_boxes(self, example):
        raise NotImplementedError()

    def get_point_string(self, grounding, mode):
        count = len(grounding.coordinates)
        if count == 0 and not self.zero_points_as_empty_list:
            return InterleavedText("There are none.")
        elif mode in ["point_then_count", "point_count"]:
            return InterleavedText(f"Counting the {PLACEHOLDER} shows a total of {count}.", multi_modal=[grounding])
        elif mode in ["count_then_point", "count_point"]:
            return InterleavedText(f"There are {count} {PLACEHOLDER}.", multi_modal=[grounding])
        elif mode == "count":
            return InterleavedText(str(count))
        elif mode is None or mode in ["point", "pointing"]:
            return InterleavedText(PLACEHOLDER, multi_modal=[grounding])
        else:
            raise NotImplementedError(mode)

    def _empty_points_answer(self, label, scale, mode) -> InterleavedText:
        """Absence answer: an empty point list if `zero_points_as_empty_list`, else the refusal."""
        return self.get_point_string(Points([], label, scale), mode)

    def _empty_tracks_answer(self, label, scale, format_as=None) -> InterleavedText:
        """Absence answer for tracking: an empty `<tracks>` if `zero_points_as_empty_list`."""
        if not self.zero_points_as_empty_list:
            return InterleavedText("There are none.")
        return InterleavedText(PLACEHOLDER, multi_modal=[VideoTracks(
            coordinates=[], label=label, scale=scale, format_as=format_as)])

    def format_points(self, example) -> InterleavedText:
        points = example.get("points", [])
        style = example["style"]
        if style in ["cosyn_point", "v3det_points"]:
            style = "point"
        elif style.startswith("aux_"):
            style = style[4:]
        if "label" in example:
            label = example["label"].lower()
        elif "label_cased" in example:
            label = example["label_cased"]
        else:
            label = example["question"]
        points = [[0, x, y] for x, y in example["points"]]
        return self.get_point_string(
            Points(points, label, example.get("point_scale"), example.get("clip_points")),
            style
        )

    def format_3d_points(self, example) -> InterleavedText:
        """Answer for 3d_pointing (label set) / point_to_depth (no label): a `<points3d>` grounding.

        Both styles emit the same points + distances; a label-less grounding drops the label and the
        closing tag, which is the only difference between the two answers.
        """
        if example["style"] == "point_to_depth":
            label = None
        elif "label" in example:
            label = example["label"].lower()
        elif "label_cased" in example:
            label = example["label_cased"]
        else:
            label = example["question"]
        coords = [(ix, x, y, d) for (ix, x, y), d in zip(map(_ix_xy, example["points"]), example["dists"])]
        # supervise_depth=False marks filler distances (2d pointing rendered in this format); the
        # measurability flag stays supervised either way.
        answer = self.get_point_string(
            Points3D(coords, label, example.get("point_scale"),
                     supervise_depth=example.get("supervise_depth", True)), "point"
        )
        fov = example.get("camera_intrinsics")
        if fov is not None:
            # The camera goes FIRST, as in the 3D-box answers, so the points are conditioned on it.
            # Plain text, so the numbers carry loss -- unlike the box3d fake-points path, this fov is
            # the real one. Also prefixes "There are none.", since the fov describes the image and not
            # the referent.
            answer = InterleavedText(f"{fov.render()} {answer.text}",
                                     multi_modal=answer.multi_modal)
        return answer

    def format_surface_normal(self, example) -> InterleavedText:
        """Answer for surface_normal: a `<pointsn>` grounding of points and their normals.

        The surface-normal twin of :meth:`format_3d_points`. Delegates to
        :func:`build_surface_normal_answer` so the SNP datasets -- which build their answers
        directly, without a formatter instance -- share the one construction site.
        """
        return build_surface_normal_answer(
            example["points"], example["normals"], example.get("point_scale"),
            example.get("supervise_normal", True), flags=example.get("flags"))

    def _given_points_question(self, example, template) -> InterleavedText:
        """Prompt embedding the given points as a label-less 2D `<points coords=...>` at `{points}`.
        Sitting in the question is what makes point-token models render them as text, not patches."""
        coords = [(0, x, y) for x, y in example["points"]]
        pts = Points(coords, None, example.get("point_scale"), example.get("clip_points"))
        return InterleavedText(template.replace("{points}", PLACEHOLDER), multi_modal=[pts])

    @staticmethod
    def _point_pair_question(example) -> InterleavedText:
        """`point_distance`'s bare prompt: the two query points as two label-less `Points`"""
        pts = [Points([(0, x, y)], None, example.get("point_scale"), example.get("clip_points"))
               for x, y in (example["p1"], example["p2"])]
        return InterleavedText(f"{PLACEHOLDER} {PLACEHOLDER}", multi_modal=pts)

    def format_video_points(self, example) -> InterleavedText:
        """
        Format video points for counting objects across frames.
        """
        if "points" not in example or "timestamps" not in example:
            return None
        if "count" in example and example["count"] == 0 and not self.zero_points_as_empty_list:
            return InterleavedText("There are none.")
        if "unanswerable" in example and example["unanswerable"]:
            text = example["explanation"] if len(example["explanation"]) > 0 else f"Sorry, I can't count {example['label']}."
            return InterleavedText(text)
        all_points = example["points"]
        all_timestamps = example["timestamps"]
        flat_points = []
        for ts, points in zip(all_timestamps, all_points):
            flat_points += [(0, ts, point["x"], point["y"]) for point in points]
        style = example["style"]
        assert style.startswith("video_")
        mode = style[6:]
        return self.get_point_string(
            VideoPoints(flat_points, example["label"], 100.0),
            mode
        )

    def format_multi_image_points(self, example, rng) -> Optional[InterleavedText]:
        style = example["style"]
        assert style.startswith("multi_image_")
        mode_map = {
            "multi_image_pointing": "point",
            "multi_image_counting": "count",
            "multi_image_point_then_count": "point_then_count",
            "multi_image_count_then_point": "count_then_point",
        }
        mode = mode_map.get(style, "point")
        points = np.array(example["points"])
        label = example.get("label", "")
        scale = self._get_scale(example)
        if scale[0] is None:
            scale = None
        coordinates = [(int(ix), x, y) for ix, x, y in points] if len(points) > 0 else []
        return self.get_point_string(Points(
            coordinates=coordinates, label=label, scale=scale), mode)

    def format_multi_points(self, example, rng) -> Optional[InterleavedText]:
        """Format multi-image pointing and counting.

        Generates questions and answers for pointing to and counting objects across multiple images.
        Supports various modes: pointing only, counting only, or combined operations.
        """

        def point_count():
            """Point and Count in randomized order to specific object(s) in the images with modified selection logic"""
            # Get unique normalized labels and select one
            selected_normalized_label, selected_label = self._select_normalized_human_readable_label(example, rng)

            # about 10% of the time select a negative label.
            # if rng.random() < 0.1:
            #     selected_normalized_label = rng.choice(NEGATIVE_LABELS)
            #     selected_label = selected_normalized_label  # negative labels are already human-readable

            # Use ALL images in the example, not just valid ones
            all_images = list(range(len(example["normalized_labels"])))
            n_images = len(all_images)

            # Check if the selected label exists in any of the images
            label_exists = False
            for i, (label, points) in enumerate(zip(example["normalized_labels"], example["points"])):
                if label == selected_normalized_label and len(points) > 0:
                    label_exists = True
                    break

            if self.p_multi_point_all_image:
                if n_images == 1 or rng.random() < self.p_multi_point_all_image:
                    selected_images = "all images"
                else:
                    n_images_to_select = rng.randint(1, n_images)
                    selected_images = rng.choice(all_images, n_images_to_select, replace=False)
                    selected_images = ", ".join([f"image_{i+1}" for i in selected_images])
            else:
                # Randomly select from 1 to total number of available images plus "all images" option
                n_images_to_select = rng.randint(1, n_images + 1) if n_images >= 1 else n_images
                selected_images = rng.choice(all_images, size=n_images_to_select, replace=False)

                # Randomly select between "all images" or specific image list
                if n_images_to_select == n_images and rng.random() < 0.5:
                    selected_images = "all images"
                else:
                    selected_images = ", ".join([f"image_{i+1}" for i in selected_images])

            style = example.get("style")
            if selected_images == "all images" and style == "multi_image_pointing":
                # 50% chance to use a template that does not name the images
                if rng.random() < 0.5:
                    prompt_template = rng.choice(self.prompts["pointing"] + MULTI_IMAGE_POINTING_PROMPTS)
                    question = prompt_template.format(label=selected_label)
                else:
                    prompt_template = rng.choice(self.prompts[style])
                    question = prompt_template.format(
                        selected_images=selected_images,
                        selected_label=selected_label
                    )

                # NOTE: when "all images", we can always consider Qs without selected images.
            else:
                prompt_template = rng.choice(self.prompts[style])
                question = prompt_template.format(
                    selected_images=selected_images,
                    selected_label=selected_label
                )

            # Determine mode based on style
            if style == "multi_image_pointing":
                mode = "point"
            elif style == "multi_image_counting":
                mode = "count"
            elif style == "multi_image_point_then_count":
                mode = "point_then_count"
            elif style == "multi_image_count_then_point":
                mode = "count_then_point"

            if not label_exists:
                answer = self._empty_points_answer(selected_label, self._get_scale(example), mode)
            else:
                # Find images that have this label with points for the answer
                # Only consider the selected images, not all images
                if selected_images == "all images":
                    valid_images = []
                    for i, (label, points) in enumerate(zip
                                                            (example["normalized_labels"], example["points"])):
                        if label == selected_normalized_label and len(points) > 0:
                            valid_images.append(i)
                else:
                    # Convert "image_1, image_2" to [0, 1]
                    selected_indices = [int(img.split('_')[1]) - 1
                                        for img in selected_images.split(', ')]
                    valid_images = []
                    for i in selected_indices:
                        if (i < len(example["normalized_labels"]) and
                            example["normalized_labels"][i] == selected_normalized_label and
                            len(example["points"][i]) > 0):
                            valid_images.append(i)

                if not valid_images:
                    answer = self._empty_points_answer(selected_label, self._get_scale(example), mode)
                else:
                    # Prep for format_multi_image_points
                    points_list = []
                    for i in valid_images:
                        points = example["points"][i]
                        if points:
                            # Convert points from dict format {'x': x, 'y': y} to tuple format (x, y)
                            # handle very few negative values in the points
                            for point in points:
                                if example.get("clip_points"):
                                    scale = example['point_scale']
                                    if isinstance(point, dict) and 'x' in point and 'y' in point:
                                        x, y = max(0, min(point['x'], scale)), max(0, min(point['y'], scale))
                                        points_list.append((i, x, y))
                                    elif isinstance(point, (list, tuple)) and len(point) == 2:
                                        x, y = max(0, min(point[0], scale)), max(0, min(point[1], scale))
                                        points_list.append((i, x, y))
                                else:
                                    points_list.append([i, point[0], point[1]])

                    if points_list:
                        # Get scales for the selected images in the same order as points_list
                        answer = self.get_point_string(
                            Points(points_list, selected_label, self._get_scale(example)),
                            mode
                        )
                    else:
                        answer = self._empty_points_answer(
                            selected_label, self._get_scale(example), mode)

            return question, answer

        # Store category functions in a dictionary
        qa_categories = {
            "multi_image_pointing_counting": point_count,
        }

        category_names = list(qa_categories.keys())
        weights = [1 if name == "multi_image_pointing_counting" else 0 for name in category_names]
        selected_category = rng.choice(category_names, p=weights)
        category_function = qa_categories[selected_category]

        return category_function()

    def _sample_initial_point(self, frames_data, input_point_id, is_training, rng):
        """
        Sample a single initial point from the first visible frame for the given point_id.
        Used for finding initial query point to track for single point tracking.
        If training, sample randomly among visible points.

        Returns:
            Dict with keys: id, point [x,y], time, frame
        """

        # Sample randomly among visible points
        visible_points = []
        for frame_data in frames_data:
            for point_id, point_info in frame_data["points"].items():
                if point_id == input_point_id:
                    if not point_info.get("occluded", False):
                        visible_points.append({
                            'id': point_id,
                            'point': point_info["point"],
                            'time': frame_data["time"],
                            'frame': frame_data["frame"]
                        })

        if not visible_points:
            return None

        if is_training and self.sample_random_initial_point: # sample beginning or any visible point
            return rng.choice(visible_points) if rng.random() < 0.2 else visible_points[0]
        else: # pick the first visible point for eval
            return visible_points[0]

    def _filter_frames_to_video(self, frames_data, video_timestamps, eps=1e-2):
        """
        Filter frames_data to only include frames that match actual video timestamps.
        Uses numpy broadcasting for efficient comparison.
        """
        if not frames_data or video_timestamps is None or len(video_timestamps) == 0:
            return []

        # Extract frame times from frames_data
        frame_times = np.array([parse_timestamp(f["time"]) for f in frames_data])

        # Compute difference matrix: (n_frames, n_video_timestamps)
        video_timestamps = np.array(video_timestamps)
        diff_matrix = np.abs(frame_times[:, None] - video_timestamps)

        # Find minimum difference for each frame and corresponding video index
        min_diffs = np.min(diff_matrix, axis=1)
        closest_indices = np.argmin(diff_matrix, axis=1)

        # Filter frames that have a match within epsilon
        filtered_frames = []
        for i, frame_data in enumerate(frames_data):
            if min_diffs[i] < eps:
                filtered_frame = dict(frame_data)
                # filtered_frame["frame"] = int(closest_indices[i])
                # filtered_frame["time"] = float(video_timestamps[closest_indices[i]])
                filtered_frames.append(filtered_frame)

        return filtered_frames

    def _sample_at_fps(self, frames_data, sampling_fps):
        """
        Sample frames at specified fps interval.
        Trick: generate timestamp grids based on sampling_fps, then use _filter_frames_to_video to algin frames.
        """
        if not frames_data or sampling_fps <= 0:
            return frames_data

        sampling_interval = 1.0 / sampling_fps

        # Generate target times on the sampling grid
        start_time = parse_timestamp(frames_data[0]["time"])
        end_time = parse_timestamp(frames_data[-1]["time"])

        # Align to grid: find first grid point >= start_time
        first_grid_point = np.ceil(start_time / sampling_interval) * sampling_interval

        # Generate grid points
        target_times = np.arange(first_grid_point, end_time + 1e-6, sampling_interval)

        # Use filter_frames_to_video to find closest frames to these target times
        return self._filter_frames_to_video(frames_data, target_times)

    def format_video_object_track_points(self, example, is_training=False, rng=None) -> InterleavedText:
        """
        Format video points for tracking objects across frames.
        Keep only frames that match actual video timestamps.
        Sample frames at specified sampling fps for per-frame tracking.
        """
        style = example["style"]
        # `style` picks the prompt, `base_style` the frames; they differ only for the box3d variants.
        base_style = VIDEO_TRACK_BOX3D_STYLES.get(style, style)
        format_as = "box3d" if style in VIDEO_TRACK_BOX3D_STYLES else None
        label = example["label"]
        sampling_fps = example["sampling_fps"]
        input_points = None
        scale = self._get_scale(example)

        if not example.get("points"):
            prompt_keywords = dict(label=label)
            if sampling_fps and sampling_fps > 0:
                prompt_keywords["fps"] = str(int(sampling_fps))
            prompt = apply_keyword_prompt(self.prompts[style], prompt_keywords, rng, dbg=self.debug)
            return prompt, self._empty_tracks_answer(label, scale, format_as)

        # Get actual video timestamps if available
        video_info = example.get("video", {})
        timestamps = video_info.get("timestamps", None)

        # Filter frames to match actual video timestamps
        frames_data = example["points"]
        frames_data = self._filter_frames_to_video(frames_data, timestamps)
        output_frame_data = frames_data
        initial_point_grounding = None
        if base_style == "video_point_track_per_frame":
            if sampling_fps and sampling_fps > 0:
                output_frame_data = self._sample_at_fps(frames_data, sampling_fps)

        elif base_style == "video_point_ground_start_end":
            output_frame_data = UnifiedPointFormatter._filter_all_but_start_end(frames_data)

        elif base_style == "video_single_point_track_per_frame":
            initial_points = example.get("initial_points")
            if not initial_points:
                initial_point = self._sample_initial_point(
                    frames_data, input_point_id=0, is_training=is_training, rng=rng)
                if initial_point is None:
                    print("No visible initial point found after filtering, sampling from original frames instead.")
                    initial_point = self._sample_initial_point(
                        example["points"], input_point_id=0, is_training=is_training, rng=rng)
                assert initial_point is not None, "No visible initial point found for single point tracking"
                initial_points = [initial_point]

            if sampling_fps and sampling_fps > 0:
                frames_data = self._sample_at_fps(frames_data, sampling_fps)

            output_frame_data = UnifiedPointFormatter._filter_for_initial_points(frames_data, initial_points)
            assert sorted(x["id"] for x in initial_points) == list(range(len(initial_points)))
            initial_point_grounding = VideoPoints(
                coordinates=[(0, x['time'], x['point'][0], x['point'][1]) for x in initial_points],
                label=label,
                scale=scale,
            )
        else:
            raise NotImplementedError(f"Unsupported video point style: {style}")

        # Convert filtered frames_data to VideoTracks grounding object
        coordinates = []
        for frame_data in output_frame_data:
            for obj_id, point_info in frame_data['points'].items():
                if point_info.get('occluded', False) or point_info['point'] is None:
                    continue
                x, y = point_info['point']
                coordinates.append((0, obj_id, frame_data['time'], x, y))
        if coordinates:
            output = InterleavedText(PLACEHOLDER, multi_modal=[VideoTracks(
                coordinates=coordinates, label=label, scale=scale,
                # Only the ANSWER: a box3d rendering carries loss and refuses to be an input,
                # so `initial_point_grounding` stays plain points whatever this says.
                format_as=format_as)])
        elif self.zero_points_as_empty_list:
            output = self._empty_tracks_answer(label, scale, format_as)
        elif not frames_data:
            output = InterleavedText("No tracks available.")
        else:
            output = InterleavedText("There are none.")

        # Build prompt as InterleavedText, embedding initial point grounding where needed
        prompt_keywords = dict(label=label)
        if sampling_fps and sampling_fps > 0:
            prompt_keywords["fps"] = str(int(sampling_fps))
        if initial_point_grounding is not None:
            prompt_keywords["input_points"] = PLACEHOLDER
        if base_style == "video_point_track_per_frame" and prompt_keywords.get("fps") == '2' and rng.random() < 0.5:
            del prompt_keywords["fps"]
            prompt_text = apply_keyword_prompt(self.prompts[style + "_default_fps"], prompt_keywords, rng, dbg=self.debug)
        else:
            prompt_text = apply_keyword_prompt(self.prompts[style], prompt_keywords, rng, dbg=self.debug)
        if initial_point_grounding is not None:
            prompt = InterleavedText(text=prompt_text, multi_modal=[initial_point_grounding])
        else:
            prompt = InterleavedText(text=prompt_text)
        return prompt, output

    def format_refexp(self, example, is_training):
        return example["query"], InterleavedText(multi_modal=[
            BoundingBoxes(
                coordinates=[[0] + list(x) for x in example["bboxes"]],
                label=example["label"],
            ),
        ])

    def select_vqa_answer(self, answers, rng):
        if answers is None or isinstance(answers, str):
            return answers
        answers = [a for a in answers if a.strip()]
        if not answers:
            raise ValueError("No non-empty answers")
        if self.select_answer == "first":
            return min(answers)
        if self.select_answer == "best":
            counts = Counter(answers)
            max_count = max(counts.values())
            candidates = [k for k, v in counts.items() if v == max_count]
            return candidates[rng.randint(0, len(candidates))]
        else:
            raise NotImplementedError(self.select_answer)

    @classmethod
    def update_legacy_settings(cls, config):
        assert not config.pop("legacy_3d_box_prompt", False), "legacy_3d_box_prompt is no longer supported"
        config.pop("use_seperate_non_pointing_qa_style", None)
        assert not config.pop("use_seperate_count_without_pointing_style", False), \
            "use_seperate_count_without_pointing_style is no longer supported"
        if "det3d_template_rate" not in config:
            config.det3d_template_rate = 0.0
        return config

    @property
    def prompts(self):
        """Prompt templates by style"""
        if self.prompt_version == "molmo2":
            return ChainMap(GENERAL_PROMPTS_MOLMO2, GENERAL_PROMPTS_V1)
        if self.prompt_version == "molmo3":
            return GENERAL_PROMPTS_V1
        raise ValueError(f"unknown prompt_version {self.prompt_version!r}")

    def _is_demo_style(self, style) -> bool:
        return style in DEMO_STYLES or (self.surface_normal_demo_style and style == "surface_normal")

    def get_system_prompt(self, style, for_inference, messages, is_training, rng):
        # For eval only dataset
        if self.eval_system_prompt_mapping is not None and style in self.eval_system_prompt_mapping:
            # Prioritize eval system prompt mapping if provided
            style = self.eval_system_prompt_mapping[style]
        else:
            if style == "eval_short_answer":
                style = "vqa2"
            elif style == "eval_multiple_choice":
                style = "a_okvqa_mc"
            elif style == "video_eval_short_answer":
                style = "video_short_answer"
            elif style == "video_eval_multiple_choice":
                style = "video_multiple_choice"
            elif style == "video_eval_multiple_choice_w_subtitle":
                style = "video_multiple_choice_w_subtitle"
            elif style.startswith("eval_multi_image_"):
                style = style[len("eval_"):]
            if style == "3d_det_eval":
                style = self.det3d_eval_style

        if self.system_prompt == "style":
            return style + ":"

        elif self.system_prompt == "demo_or_style":
            if style == "android_control" or style == "demo":
                # android is a special case since I hacked in prefix in the preprocessor
                prefix = ""
            elif self._is_demo_style(style) and rng.random() > 0.1 and not self.debug:
                # Use style prompt 10% of the time so we can still get task-specific output
                prefix = ""
            else:
                prefix = style + ":"

        elif self.system_prompt == "demo_or_style_v2":
            # not percent chance to style use the style tag, all MC questions do not get a
            # style tag
            if self._is_demo_style(style) or style in VIDEO_MC_STYLES or style in IMAGE_MC_STYLES:
                prefix = ""
            else:
                prefix = style + ":"

        elif self.system_prompt == "demo_or_style_v3":
            if self._is_demo_style(style) or style in VIDEO_MC_STYLES or style in IMAGE_MC_STYLES or style in POINT_AS_STYLES:
                prefix = ""
            else:
                prefix = style + ":"

        elif self.system_prompt == "none":
            prefix = ""

        elif self.system_prompt in ["style_and_length", "style_and_length_v2"] and (
            style in ["pointing", "point_count", "cosyn_point", "text_sft", "aux_pointing", "aux_point_count",
                      "3d_pointing", "aux_3d_pointing", "point_to_depth", "v3det_points",
                      "video_point", "video_point_count", "video_count", "video_count_point"] + SEGMENTATION_STYLES):
            prefix = style + ":"

        elif self.system_prompt in ["style_and_length_v3"]:
            if style in ["transcript", "long_caption"]:
                if for_inference:
                    n = self.default_inference_len
                elif rng.random() > 0.10:
                    n = len(messages[-1])
                    n += int(rng.normal(scale=25))
                    n = n // 15
                else:
                    n = None
                if n is not None:
                    prefix = style + " " + str(n) + ":"
                else:
                    prefix = style + ":"
            else:
                prefix = style + ":"
        elif for_inference and self.system_prompt in ["style_and_length", "style_and_length_v2"]:
            v2 = self.system_prompt == "style_and_length_v2"
            inference_len = self.default_inference_len
            n = None if inference_len is None else str(inference_len)
            if n is not None and len(n) > 0:  # allow empty string to signal unconditioned
                prefix = style + " " + n + ":"
            else:
                if self.system_prompt in ["style_and_length_v2"]:
                    prefix = style + ":"
                else:
                    prefix = style + " :"
        elif self.system_prompt in ["style_and_length", "style_and_length_v2"]:
            std = 25
            if rng.random() > 0.10:
                n = len(messages[-1])
                n += int(rng.normal(scale=std))
                n = n // 15
            else:
                n = None
            if n is not None:
                prefix = style + " " + str(n) + ":"
            else:
                if self.system_prompt in ["style_and_length_v2"]:
                    prefix = style + ":"
                else:
                    prefix = style + " :"
        elif self.system_prompt == "no_style":
            prefix = ""
        else:
            raise NotImplementedError(self.system_prompt)

        return prefix

    def format_input_timestamps(self, rng, timestamps):
        """Format input timestamp as text"""
        timestamps = [parse_timestamp(x) for x in timestamps]
        if self.timestamp_mode == "rng-v1":
            raise NotImplementedError()
        if self.timestamp_mode == "50-percent-seconds":
            if rng.random() > 0.5:
                return True, [str(round(x, self.seconds_decimal_places)) for x in timestamps]
            else:
                return False, [seconds_to_timestamp(x, self.seconds_decimal_places) for x in timestamps]
        elif self.timestamp_mode == "seconds-to-tenth":
            return True, [str(round(x, 1)) for x in timestamps]
        elif self.timestamp_mode == "seconds":
            return True, [str(round(x, self.seconds_decimal_places)) for x in timestamps]
        else:
            raise NotImplementedError()

    def _det3d_user_prompt(self, example, label, rng, for_inference, video=False):
        prompts = VIDEO_DET3D_PROMPTS if video else DET3D_PROMPTS
        if self.det3d_prompt_templates:
            if "hfov" in example or "vfov" in example:
                raise ValueError("det3d_prompt_templates does not support hfov/vfov in the prompt")
            return apply_keyword_prompt(prompts, dict(label=label), rng, dbg=self.debug or for_inference)
        if "hfov" in example:
            return f"Find the 3D boxes for {label}, vfov={example['vfov']:.2f} and hfov={example['hfov']:.2f}."
        if not for_inference and rng is not None and rng.random() < self.det3d_template_rate:
            return apply_keyword_prompt(prompts, dict(label=label), rng, dbg=self.debug)
        return f"Find the 3D boxes for {label}."

    def get_user_prompt(
        self, example, is_training=True, for_inference=False, rng=None
    ) -> Tuple[InterleavedText, InterleavedText, dict]:
        """Build a list of strings of what a user might type in to the model for the given example,
        and its responses, by applying a prompt template to the fields in `example`

        Uses the `style` field to understand what the task/output style is
        """
        video_object_track_styles = [
            "video_point_track_per_frame", "video_point_ground_start_end", "video_single_point_track_per_frame",
        ] + list(VIDEO_TRACK_BOX3D_STYLES)
        video_point_track_styles = [
            "video_point_track_per_frame_with_occlusion",
            "video_point_track_all_frames_with_occlusion"
        ]
        multi_image_pointing_styles = [
            "multi_image_pointing",
            "multi_image_counting",
            "multi_image_point_then_count",
            "multi_image_count_then_point",
        ]

        style = example.get("style")
        output = None
        metadata = None
        if "prompt" in example:
            # Examples have a complete user prompt pre-specified, usually for eval sets
            prompt = example["prompt"]

        elif self.prompt_templates == "none":
            # Bare-bone prompt with no templating or instructions
            if "prompt" in example:
                prompt = example["prompt"]
            elif style is not None and style.startswith("molmo_3d_det_"):
                # Even in "none" mode we must render our templates (dataset no
                # longer emits a pre-built "question" field). Use the first
                # template deterministically.
                prompt = apply_keyword_prompt(
                    self.prompts[style], example, rng, dbg=True
                )
            elif style in ["pointing", "point_count", "point_then_count", "cosyn_point",
                           "v3det_points", "aux_pointing", "aux_point_count"]:
                if "question" in example:
                    prompt = example["question"]
                else:
                    if "label" in example:
                        prompt = example["label"]
                        prompt = prompt.lower()
                    else:
                        prompt = example["label_cased"]
                if not for_inference:
                    output = self.format_points(example)
            elif style in ["3d_pointing", "aux_3d_pointing"]:
                # aux_ (audit-failed) differs only in the style token, as for `aux_pointing`
                if "question" in example:
                    prompt = example["question"]
                elif "label" in example:
                    prompt = example["label"].lower()
                else:
                    prompt = example["label_cased"]
                if not for_inference:
                    output = self.format_3d_points(example)
            elif style == "surface_normal":
                if "question" in example:
                    prompt = example["question"]
                else:
                    prompt = example["label"].lower()
                if not for_inference:
                    output = self.format_surface_normal(example)
            elif style == "point_to_depth":
                prompt = self._given_points_question(example, "{points}")
                if not for_inference:
                    output = self.format_3d_points(example)
            elif style == "point_distance":
                # the two points alone, answered in the short form
                prompt = self._point_pair_question(example)
                if not for_inference:
                    output = example["short_answer"]
            elif "question" in example and ("options" in example or "unlabelled_options" in example):
                output, prompt, metadata = self.format_options(example)
            elif "timestamp" in example:
                prompt = str(round(example["timestamp"], 2))
            elif "start_time" in example:
                prompt = str(round(example["start_time"], 2)) + "-" + str(round(example["end_time"], 2))
            elif "question" in example:
                prompt = example["question"]
            elif style in SEGMENTATION_STYLES:
                label = example['label']
                prompt = label
                if "segmentations" in example:
                    output = InterleavedText(multi_modal=[Segmentation(
                        example["segmentations"], label=label, annotation_image_size=example.get("polygon_image_size"),
                        mm_ids=example.get("mm_ids"),
                    )])
            else:
                prompt = ""

        elif self.prompt_templates in ["uber_model", "uber_model_v2"]:
            if self.prompt_templates == "uber_model_v2":
                template_all_multiple_choice = True
            else:
                template_all_multiple_choice = False

            # We template long captions and pointing since they are "demo" tasks, and use
            # plain text for everything else
            if style in [
                "long_caption",
                "short_caption",
                "video_long_caption",
                "video_short_caption",
                "video_transcript",
                "video_motion_caption",
                "video_object_caption",
            ] and "question" not in example:
                prompt = apply_keyword_prompt(self.prompts[style], example, rng, dbg=self.debug)
            elif style == "video_frame_caption_timestamp":
                in_seconds, (timestamp_str,) = self.format_input_timestamps(rng, [example["timestamp"]])
                prompt = apply_keyword_prompt(
                    self.prompts[style + ("_in_seconds" if in_seconds else "")],
                    dict(example, timestamp=timestamp_str),
                    rng, dbg=self.debug)
            elif style in ["video_clip_caption_start_end", "video_clip_transcript_start_end"]:
                in_seconds, (start_str, end_str) = self.format_input_timestamps(
                    rng, [example["start_time"], example["end_time"]])
                prompt = apply_keyword_prompt(
                    self.prompts[style + ("_in_seconds" if in_seconds else "")],
                    dict(example, start_time=start_str, end_time=end_str),
                    rng, dbg=self.debug)
            elif style == "video_short_answer":
                prompt = apply_keyword_prompt(self.prompts[style], example, rng, dbg=self.debug)
            elif "_exp" in style:
                prompt = apply_keyword_prompt(self.prompts["chain_of_thought"], example, rng, dbg=self.debug)
            elif style in ["pointing", "point_count", "point_then_count", "cosyn_point"]:
                if "question" in example:
                    prompt = example["question"]
                else:
                    if "label" in example:
                        prompt = example["label"]
                        if rng.random() > 0.5:
                            prompt = prompt.lower()
                    else:
                        prompt = example["label_cased"]
                    prompt = apply_keyword_prompt(self.prompts[style], dict(example, label=prompt), rng, dbg=self.debug)
                if not for_inference:
                    output = self.format_points(example)
            elif style == "3d_pointing":
                if "question" in example:
                    prompt = example["question"]
                else:
                    label = example["label"].lower() if "label" in example else example["label_cased"]
                    prompt = apply_keyword_prompt(
                        self.prompts[style], dict(example, label=label), rng, dbg=self.debug)
                if not for_inference:
                    output = self.format_3d_points(example)
            elif style == "surface_normal":
                if "question" in example:
                    prompt = example["question"]
                else:
                    label = example["label"].lower() if "label" in example else example["label_cased"]
                    prompt = apply_keyword_prompt(
                        self.prompts[style], dict(example, label=label), rng, dbg=self.debug)
                if not for_inference:
                    output = self.format_surface_normal(example)
            elif style == "point_to_depth":
                prompts = self.prompts[style]
                template = prompts[0] if self.debug else prompts[rng.randint(0, len(prompts))]
                prompt = self._given_points_question(example, template)
                if not for_inference:
                    output = self.format_3d_points(example)
            elif style == "point_distance":
                # question and answer are sampled by the dataset
                prompt = example["question"]
                if not for_inference:
                    output = example["answer"]
            elif style == "camera_pose":
                # No `output`: the answer comes from `answer_segments` below.
                prompt = apply_keyword_prompt(self.prompts[style], example, rng, dbg=self.debug)
            elif style == "camera_intrinsics":
                # Plain-text answer, so no `output`: `example["answer"]` carries the fov tag.
                prompt = apply_keyword_prompt(self.prompts[style], example, rng, dbg=self.debug)
            elif style in video_object_track_styles:
                prompt, output = self.format_video_object_track_points(example, is_training, rng)
            elif style == "refexp":
                prompt, output = self.format_refexp(example, is_training)
            elif style in ["segmentation"]:
                prompt = example["question"]
                if "segmentations" in example:
                    output = InterleavedText(multi_modal=[Segmentation(
                        example["segmentations"], mm_ids=example.get("mm_ids"))])
            elif style in ["points_as_3d_det"]:
                # Must produce the exact same input query as the "3d_detection" branch so
                # points-as-3d-boxes and real 3d boxes are indistinguishable to the model.
                label = example["label"] if "label" in example else example["label_cased"]
                if rng.random() > 0.8:
                    label = label.lower()
                fov = None
                # a fake fov is per image, so the prompt can only state one for a single image
                multi_image = isinstance(example["image"], (list, tuple))
                if (is_training and not multi_image and self.points_as_3d_fake_fov
                        and rng.random() < self.points_as_3d_fake_fov):
                    # Possibly add a randomized FOV to match det3d prompts
                    fov = _fake_fov(example["image"], rng)
                    example = dict(example, hfov=fov[0], vfov=fov[1])
                prompt = self._det3d_user_prompt(example, label, rng, for_inference)
                points = [list(_ix_xy(p)) for p in example["points"]]
                output = InterleavedText(multi_modal=[Points(
                    points, label, example.get("point_scale"), example.get("clip_points"), format_as="box3d", fov=fov,
                    measurable=example.get("measurable"))])
            elif style in ["3d_detection", "3d_det_eval", "3d_detection_from_jitter", "3d_detection_from_jitter_supervised"]:
                label = example["label"]
                if style in ["3d_detection_from_jitter"] and is_training and self.template_unsupervised_detection_categories:
                    if rng.random() > 0.05:
                        template = rng.choice(get_expression_templates())
                        assert "{CAT}" in template
                        label = template.replace("{CAT}", label)

                if "question" in example:
                    prompt = example["question"]
                else:
                    prompt = self._det3d_user_prompt(example, label, rng, for_inference)
                if "3d_boxes" in example:
                    boxes: BoundingBoxes3D = example["3d_boxes"]
                    boxes = replace(boxes, label=label)
                    if style in ["3d_detection_from_jitter"]:

                        boxes = replace(boxes, format_as="from_jitter")
                    if style in ["3d_detection_from_jitter_supervised"]:
                        boxes = replace(boxes, format_as="from_jitter_supervised")
                    output = InterleavedText(multi_modal=[boxes])
            elif style in SEGMENTATION_STYLES:
                label = example['label']
                if self.segmentation_prompt == "v3":
                    parts = example['label'].split()
                    first_word = parts[0]
                    if first_word.lower() in ["a", "an", "the"] and len(parts) > 1:
                        label = ' '.join(parts[1:])
                    if label[0].isupper() and (rng.random() > 0.1):
                        label = label[0].lower() + label[1:]
                    prompts = SEGMENTATION_PROMPTS
                    if example.get("mm_ids") is not None:
                        prompts = SEGMENTATION_PROMPTS + MULTI_IMAGE_SEGMENTATION_PROMPTS
                    prompt = apply_keyword_prompt(prompts, dict(label=label), rng, dbg=self.debug)
                    if "segmentations" in example:
                        output = InterleavedText(multi_modal=[Segmentation(
                            example["segmentations"], label=label, annotation_image_size=example.get("polygon_image_size"),
                            mm_ids=example.get("mm_ids"),
                        )])
                else:
                    if self.segmentation_prompt == "v2":
                        if label[0].isupper():
                            if not is_training or (rng.random() > 0.1):
                                label = label[0].lower() + label[1:]
                        first_word = example['label'].split()[0]
                        if first_word.lower() not in ["a", "an", "the"]:
                            if not is_training or (rng.random() > 0.2):
                                label = f"the {label}"
                        prompt = f"Segment {label}"
                    else:
                        p = rng.random()
                        if p < 0.05:
                            prompt = f"Segment a {label}"
                        elif p < 0.15:
                            prompt = f"Segment {label}"
                        else:
                            prompt = f"Segment the {label}"
                    if "segmentations" in example:
                        output = InterleavedText(multi_modal=[Segmentation(
                            example["segmentations"], annotation_image_size=example.get("polygon_image_size"),
                            mm_ids=example.get("mm_ids"))])
            elif style in [
                "video_point",
                "video_point_count",
                "video_count",
                "video_count_point",
            ]:
                if "question" in example:
                    prompt = example["question"]
                else:
                    prompt = apply_keyword_prompt(self.prompts[style], example, rng, dbg=self.debug)
                output = self.format_video_points(example)
            elif style in ["video_points_as_3d_det"]:
                label = example["label"]
                if is_training and self.template_unsupervised_detection_categories:
                    if rng.random() > 0.05:
                        template = rng.choice(get_expression_templates())
                        assert "{CAT}" in template
                        label = template.replace("{CAT}", example["label"])
                prompt = self._det3d_user_prompt(example, label, rng, for_inference, video=True)
                output = self.format_video_points(dict(example, style="video_point"))
                if output.multi_modal:
                    output = InterleavedText(
                        multi_modal=[replace(output.multi_modal[0], format_as="box3d")])
                # else a text answer (zero count or unanswerable), the same for boxes
            elif style in multi_image_pointing_styles:
                metadata = example.get("metadata", {})
                if "normalized_labels" in example:
                    prompt, output = self.format_multi_points(example, rng)
                else:
                    prompt = apply_keyword_prompt(
                        self.prompts["pointing"] + MULTI_IMAGE_POINTING_PROMPTS, example, rng, dbg=self.debug)
                    output = self.format_multi_image_points(example, rng)
                    gr = output.multi_modal
            elif "prompt" in example:
                prompt = example["prompt"]
            elif "question" in example and ("options" in example or "unlabelled_options" in example):
                if template_all_multiple_choice:
                    prompt, output, metadata = self.template_options(example, is_training, rng)
                else:
                    output, prompt, metadata = self.format_options(example)
                    if style in VIDEO_MC_STYLES and self.template_video_mc_questions:
                        # apply template on top of formatted options
                        options_text = prompt.replace(example["question"], "").strip()
                        prompt = apply_keyword_prompt(self.prompts[style], dict(example, question=example["question"], options=options_text), rng, dbg=self.debug)
            elif "question" in example:
                prompt = example["question"]
            else:
                prompt = ""
        else:
            raise NotImplementedError(self.prompt_templates)

        if output is None and not for_inference:
            if "answer_segments" in example:
                # `[(text, is_supervised), ...]`; checked before `answer`, which holds the same
                # text with every token supervised.
                output = InterleavedText(
                    PLACEHOLDER, [CameraParam(list(example["answer_segments"]))])
            elif "answers" in example:
                output = self.select_vqa_answer(example["answers"], rng)
            elif "answer" in example:
                output = example["answer"]
                if "answer_annotations" in example:
                    output = self.format_annotated_text(output, example["answer_annotations"])
                elif "explanation" in example:
                    output = example["explanation"] + " Answer: " + output
            elif "answer_with_points" in example:
                output = example["answer_with_points"]
            elif "text" in example:
                output = example["text"]
            else:
                raise ValueError("No output in example, if this is an inference-only task make sure `for_inference` is True")
        return prompt, output, metadata

    def _resolve_legacy_prompt(self, message: dict) -> dict:
        """A `surface_normal` example with a `legacy_prompt`, as the `user_qa` example it used to be
        under `legacy_surface_normal_nl_prompt`, else as is."""
        message = dict(message)
        legacy_prompt = message.pop("legacy_prompt")
        if not self.legacy_surface_normal_nl_prompt:
            return message
        assert message["style"] == "surface_normal", message["style"]
        out = {k: v for k, v in message.items()
               if k not in ("label", "style", "points", "normals", "point_scale", "flags")}
        out.update(prompt=legacy_prompt, style="user_qa")
        if "points" in message:
            out["answer"] = build_surface_normal_answer(
                message["points"], message["normals"], message.get("point_scale"),
                flags=message.get("flags"))
        return out

    def _format_example(self, message, example, is_training, for_inference, rng):
        separate_message = message is not None
        if not separate_message:
            message = example
        if isinstance(message, dict) and "legacy_prompt" in message:
            message = self._resolve_legacy_prompt(message)
        metadata = {}
        for k in ["answer_idx", "answers", "answer", "points", "options"]:
            if k in message:
                metadata[k] = message[k]

        msg_weight = None
        if isinstance(message, str):
            messages = [message]
        elif isinstance(message, list):
            messages = message
        elif "messages" in message:
            # Example directly contains the prompts/message to use
            messages = message["messages"]
        elif isinstance(message, dict):
            if "image" in example:
                message = dict(message, image=example["image"])
            if "weight" in message and separate_message:
                # We currently don't support per-message weight and per-example weight
                assert "weight" not in example
                msg_weight = message["weight"]

            # An example that requires a custom prompt
            if "video" in example:
                video = example["video"]
                if hasattr(video, "timestamps"):  # JAMES: use loaded video to sample point tracks with aligned timestamps and fps
                    message["video"] = {"timestamps": video.timestamps, "target_fps": video.target_fps}
            if "multi_turn_messages" in message:
                messages = []
                # multi-turn conversations that needs to be formatted through `get_user_prompt`
                for turn_message in message["multi_turn_messages"]:
                    prompt, response, extra_metadata = self.get_user_prompt(
                        turn_message, is_training, for_inference=for_inference, rng=rng
                    )
                    assert response is not None
                    messages += [prompt, response]
            else:
                prompt, response, extra_metadata = self.get_user_prompt(
                    message, is_training, for_inference=for_inference, rng=rng
                )
                if extra_metadata:
                    metadata.update(extra_metadata)
                if not for_inference:
                    assert response is not None
                    messages = [prompt, response]
                else:
                    messages = [prompt]
        else:
            raise ValueError(f"Example type {type(message)} not understood")

        # Wrap strings in typed Message objects
        msg_objects = []
        for ix, s in enumerate(messages):
            if isinstance(s, str):
                s = InterleavedText(text=s)
            if ix % 2 == 0:
                msg_objects.append(UserMessage(content=s))
            else:
                msg_objects.append(AssistantMessage(content=s, weight=msg_weight))

        # Build style prompt string
        system_prefix = None
        if self.system_prompt and self.system_prompt != "none":
            style = None
            if isinstance(message, dict):
                if "multi_turn_messages" in message:
                    style = message["multi_turn_messages"][0]["style"]
                else:
                    style = message.get("style", None)
            prefix = self.get_system_prompt(style, for_inference, messages, is_training, rng=rng)
            if len(prefix) > 0:
                if len(msg_objects[0].content.text) > 0:
                    prefix = prefix + " "
                msg_objects[0].content.text = prefix + msg_objects[0].content.text
        return msg_objects, metadata

    def format_mm_data(self, ex):
        if "image" in ex:
            if isinstance(ex["image"], list):
                images = ex["image"]
                if len(images) > 1:
                    images = images[:self.max_images]
                    text = "".join(f"Image {i+1}{PLACEHOLDER}" for i in range(len(images)))
                else:
                    text = PLACEHOLDER
                return [UserMessage(InterleavedText(text=text, multi_modal=[
                    img if isinstance(img, ImageMsg) else ImageMsg(img) for img in images]))]
            elif isinstance(ex["image"], ImageMsg):
                return [UserMessage(InterleavedText(multi_modal=[ex["image"]]))]
            else:
                return [UserMessage(InterleavedText(multi_modal=[ImageMsg(ex["image"])]))]
        elif "video" in ex:
            if isinstance(ex["video"], VideoMsg):
                msg = ex["video"]
            else:
                decode_method = None
                if "metadata" in ex and "decode_method" in ex["metadata"]:
                    decode_method = ex["metadata"]["decode_method"]
                clip = None
                if "metadata" in ex and "clip_start_time" in ex["metadata"]:
                    clip = (ex["metadata"]["clip_start_time"], ex["metadata"]["clip_end_time"])
                subtitle = None
                if 'subtitle' in ex:
                    subtitle = ex['subtitle']
                sampler_overrides = {}
                if "metadata" in ex and "sampler_overrides" in ex["metadata"]:
                    sampler_overrides = ex["metadata"]["sampler_overrides"]
                fake_timestamp_fps = None
                if "metadata" in ex and "fake_timestamp_fps" in ex["metadata"]:
                    fake_timestamp_fps = ex["metadata"]["fake_timestamp_fps"]
                msg = VideoMsg(
                    ex["video"],
                    decode_method=decode_method,
                    clip=clip,
                    subtitles=subtitle,
                    sampler_overrides=sampler_overrides,
                    fake_timestamp_fps=fake_timestamp_fps
                )
            return [UserMessage(InterleavedText(multi_modal=[msg]))]
        else:
            return []

    def __call__(self, ex: Dict, is_training, for_inference, rng) -> Tuple[MessageTree, Dict]:
        """Formats structured example as a message tree"""
        mm_data = self.format_mm_data(ex)

        if "message_list" in ex:
            # Does not support returning metadata, which is fine since we are not doing inference
            messages = [self._format_example(msg, ex, is_training, for_inference, rng)[0]
                        for msg in ex["message_list"]]
            if len(messages) == 1:
                return MessageTree(mm_data + messages[0]), {}
            else:
                return MessageTree(mm_data, [MessageTree(lst) for lst in messages]), {}
        elif "messages" in ex:
            messages, meta = self._format_example(ex["messages"], ex, is_training, for_inference, rng)
        else:
            messages, meta = self._format_example(None, ex, is_training, for_inference, rng)
        if "prior_turns" in ex:
            # Completed turns placed before the example, each formatted as its own example
            prior = []
            for turn in ex["prior_turns"]:
                if "response" in turn:
                    # Pre-computed answer, e.g. a model's own prediction
                    prior += self._format_example(turn, ex, is_training, True, rng)[0]
                    prior.append(AssistantMessage(content=turn["response"], weight=turn.get("response_weight")))
                else:
                    prior += self._format_example(turn, ex, is_training, False, rng)[0]
            messages = prior + messages
        return MessageTree(mm_data + messages), meta
